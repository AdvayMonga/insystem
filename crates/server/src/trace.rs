//! W3C trace context: every request carries a `traceparent`, the caller's when valid, else a
//! new one. It is passed on to every engine a request reaches, logged with the request's trace
//! id, and echoed on the response. Nothing is exported.

use axum::extract::Request;
use axum::http::{HeaderMap, HeaderValue};
use axum::middleware::Next;
use axum::response::Response;

pub const TRACEPARENT: &str = "traceparent";
pub const TRACESTATE: &str = "tracestate";

/// Whether `s` is a `traceparent` this server can pass on: `version-trace-parent-flags` in
/// lowercase hex, ids not all zero; a version after `00` may append `-` fields.
fn valid(s: &str) -> bool {
    let b = s.as_bytes();
    let hex = |r: std::ops::Range<usize>| b[r].iter().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(c));
    let nonzero = |r: std::ops::Range<usize>| b[r].iter().any(|&c| c != b'0');
    b.len() >= 55
        && hex(0..2)
        && &b[..2] != b"ff"
        && (if &b[..2] == b"00" { b.len() == 55 } else { b.len() == 55 || b[55] == b'-' })
        && [2, 35, 52].iter().all(|&i| b[i] == b'-')
        && hex(3..35)
        && hex(36..52)
        && hex(53..55)
        && nonzero(3..35)
        && nonzero(36..52)
}

/// A new `traceparent`: random trace and parent ids, sampled.
fn generate() -> String {
    let mut r = [0u8; 24];
    getrandom::fill(&mut r).expect("os random");
    // An all-zero id is invalid; 2^-64 odds, but cheap to rule out.
    r[15] |= 1;
    r[23] |= 1;
    let hex: String = r.iter().map(|x| format!("{x:02x}")).collect();
    format!("00-{}-{}-01", &hex[..32], &hex[32..])
}

/// The request's trace id, once [`layer`] has run.
pub fn id(h: &HeaderMap) -> Option<String> {
    h.get(TRACEPARENT).and_then(|v| v.to_str().ok()).and_then(|s| s.get(3..35)).map(String::from)
}

/// Gives the request a valid `traceparent` (a new trace drops `tracestate`) and echoes it on
/// the response.
pub async fn layer(mut req: Request, next: Next) -> Response {
    let given = req.headers().get(TRACEPARENT).and_then(|v| v.to_str().ok()).filter(|s| valid(s)).map(String::from);
    let tp = match given {
        Some(tp) => tp,
        None => {
            req.headers_mut().remove(TRACESTATE);
            generate()
        }
    };
    let v = HeaderValue::from_str(&tp).expect("traceparent is ascii");
    req.headers_mut().insert(TRACEPARENT, v.clone());
    let mut resp = next.run(req).await;
    resp.headers_mut().insert(TRACEPARENT, v);
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_valid_headers() {
        assert!(valid("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"));
        assert!(valid("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00"));
        assert!(valid("01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra"));
        assert!(valid("cc-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-09"));
    }

    #[test]
    fn rejects_malformed_headers() {
        for s in [
            "",
            "garbage",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra",
            "ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",
            "00-00000000000000000000000000000000-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01",
            "00-4bf92f3577b34da6a3ce929d0e0e473g-00f067aa0ba902b7-01",
            "00_4bf92f3577b34da6a3ce929d0e0e4736_00f067aa0ba902b7_01",
            "01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01x",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-0z",
            "0é-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        ] {
            assert!(!valid(s), "{s}");
        }
    }

    #[test]
    fn generated_headers_are_valid_and_new() {
        let (a, b) = (generate(), generate());
        assert!(valid(&a) && valid(&b), "{a} {b}");
        assert_ne!(a[3..35], b[3..35]);
        let mut h = HeaderMap::new();
        h.insert(TRACEPARENT, a.parse().unwrap());
        assert_eq!(id(&h).as_deref(), Some(&a[3..35]));
    }

    #[tokio::test]
    async fn layer_keeps_valid_and_replaces_malformed() {
        use axum::routing::get;
        use tower::ServiceExt;
        let app = axum::Router::new()
            .route("/", get(|h: HeaderMap| async move { format!("{}|{}", h[TRACEPARENT].to_str().unwrap(), h.contains_key(TRACESTATE)) }))
            .layer(axum::middleware::from_fn(layer));
        let send = |tp: &str| {
            let req = axum::http::Request::get("/").header(TRACEPARENT, tp).header(TRACESTATE, "k=v").body(axum::body::Body::empty()).unwrap();
            app.clone().oneshot(req)
        };
        let good = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        let r = send(good).await.unwrap();
        assert_eq!(r.headers()[TRACEPARENT], good);
        let body = axum::body::to_bytes(r.into_body(), 1 << 10).await.unwrap();
        assert_eq!(body, format!("{good}|true"));
        let r = send("00-bad").await.unwrap();
        let echoed = r.headers()[TRACEPARENT].to_str().unwrap().to_string();
        assert!(valid(&echoed) && echoed != good);
        let body = axum::body::to_bytes(r.into_body(), 1 << 10).await.unwrap();
        assert_eq!(body, format!("{echoed}|false"));
    }
}
