# Usage: .\build.ps1 path\to\main.tex   (add -Bib if the project uses BibTeX)
param([Parameter(Mandatory)][string]$Tex, [switch]$Bib)
$env:Path = [Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')
$dir = Split-Path -Parent (Resolve-Path $Tex); $name = [IO.Path]::GetFileNameWithoutExtension($Tex)
Push-Location $dir
$args1 = '-interaction=nonstopmode', '-file-line-error', "$name.tex"
pdflatex @args1 | Out-Host
if ($Bib) { bibtex $name | Out-Host }
pdflatex @args1 | Out-Host
pdflatex @args1 | Out-Host
Pop-Location
if (Test-Path "$dir\$name.pdf") { Write-Host "OK: $dir\$name.pdf" } else { Write-Host "FAILED"; exit 1 }
