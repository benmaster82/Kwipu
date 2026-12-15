param(
    [ValidateSet('Terminale', 'API', 'Web')]
    [string]$Componente = 'Terminale',
    [string]$Modello = $env:KWIPU_LLM_MODEL,
    [ValidateSet('ollama', 'pithos')]
    [string]$Provider = 'ollama',
    [string]$PithosUrl = 'http://127.0.0.1:8080/v1'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if ($Componente -eq 'Web') {
    & npm.cmd --prefix frontend run dev -- --host 127.0.0.1
    exit $LASTEXITCODE
}
if ([string]::IsNullOrWhiteSpace($Modello)) {
    throw 'Specifica il modello linguistico con -Modello NOME. La scelta del modello e ancora in sospeso.'
}
$env:KWIPU_ROOT_DIR = $PSScriptRoot
$env:KWIPU_KNOWLEDGE_DIR = 'knowledge_base'
$env:KWIPU_STORAGE_DIR = 'storage_graph'
$env:KWIPU_EMBED_MODEL = 'nomic-embed-text'
$env:KWIPU_LLM_MODEL = $Modello
$env:KWIPU_LLM_PROVIDER = $Provider
$env:KWIPU_PITHOS_BASE_URL = $PithosUrl
$env:KWIPU_OLLAMA_BASE_URL = 'http://localhost:11434'
$env:PYTHONUTF8 = '1'
$env:BRIDGE_HOST = '127.0.0.1'
$env:BRIDGE_PORT = '8765'
if ($Componente -eq 'API') {
    & .\.venv\Scripts\python.exe -m bridge
} else {
    & .\.venv\Scripts\python.exe .\geode_graph.py --fast
}
exit $LASTEXITCODE
