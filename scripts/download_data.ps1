$ErrorActionPreference = "Stop"

$datasetUrl = "https://docs.google.com/spreadsheets/d/1I1sFHSOZa9tdQfCahF1W71L4hPrJxkf1/export?format=xlsx&gid=1562810345"
$output = Join-Path $PSScriptRoot "..\data\raw\sales_data.xlsx"

New-Item -ItemType Directory -Force -Path (Split-Path $output) | Out-Null
Invoke-WebRequest -Uri $datasetUrl -OutFile $output
Write-Host "Downloaded dataset to $output"

