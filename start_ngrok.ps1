param(
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"

$envPath = Join-Path $PSScriptRoot ".env"
if (-not (Test-Path $envPath)) {
    throw "Missing .env file. Add NGROK_AUTHTOKEN=your_token_here to Admission_bot\.env first."
}

$tokenLine = Get-Content $envPath | Where-Object { $_ -match "^\s*NGROK_AUTHTOKEN\s*=" } | Select-Object -First 1
if (-not $tokenLine) {
    throw "NGROK_AUTHTOKEN is missing. Add NGROK_AUTHTOKEN=your_token_here to Admission_bot\.env first."
}

$token = ($tokenLine -split "=", 2)[1].Trim().Trim('"').Trim("'")
if (-not $token) {
    throw "NGROK_AUTHTOKEN is empty in Admission_bot\.env."
}

$runningApp = docker ps --filter "name=admission-bot" --format "{{.Names}}"
if (-not $runningApp) {
    docker run -d --name admission-bot --env-file $envPath -p "${Port}:8000" admission-bot:latest | Out-Null
}

$oldNgrok = docker ps -a --filter "name=admission-bot-ngrok" --format "{{.Names}}"
if ($oldNgrok) {
    docker rm -f admission-bot-ngrok | Out-Null
}

docker run --rm -it `
    --name admission-bot-ngrok `
    -e NGROK_AUTHTOKEN=$token `
    ngrok/ngrok:latest `
    http "host.docker.internal:$Port"
