$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$repoRoot = Join-Path $PSScriptRoot "ultralytics"
Set-Location $repoRoot

if (-not $args -or $args.Length -eq 0) {
    Write-Host "已设置 KMP_DUPLICATE_LIB_OK=TRUE"
    Write-Host "当前目录: $repoRoot"
    Write-Host "示例:"
    Write-Host "  .\run_ultralytics.ps1 python -c `"from ultralytics import YOLO; print(YOLO)`""
    Write-Host "  .\run_ultralytics.ps1 yolo help"
    exit 0
}

if ($args.Length -eq 1) {
    & $args[0]
    exit $LASTEXITCODE
}

& $args[0] @($args[1..($args.Length - 1)])
exit $LASTEXITCODE
