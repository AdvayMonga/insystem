{{- define "insystem.name" -}}{{ .Release.Name }}-insystem{{- end -}}
{{- define "insystem.image" -}}{{ .Values.image.repository }}:{{ .Values.image.tag | default (printf "%s-%s" .Chart.AppVersion .Values.device) }}{{- end -}}
{{- define "insystem.labels" -}}
app.kubernetes.io/name: insystem
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
