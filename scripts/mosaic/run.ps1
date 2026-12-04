# Download prebuilt llama.cpp-mosaic and run MistralMosaic-24B-Instruct (chat, default) or -v2 (base) as GGUF with llama-server.
# One line (PowerShell):
#   irm https://raw.githubusercontent.com/Eureka-COM/llama.cpp-mosaic/mosaic/scripts/mosaic/run.ps1 | iex
# Options (environment variables): MOSAIC_MODEL (instruct | v2), MOSAIC_QUANT (Q4_K_M; see the model's GGUF page for the others), MOSAIC_DIR ($HOME\mistral-mosaic), MOSAIC_CTX (4096),
#   MOSAIC_PORT (8080), MOSAIC_BUILD (auto | cuda-13.5 | cuda-12.4 | cpu), MOSAIC_NGL (GPU layers; default: llama.cpp fits them to the GPU memory), MOSAIC_TAG (latest release)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

function Get-Opt($name, $default) { $v = [Environment]::GetEnvironmentVariable($name); if ([string]::IsNullOrEmpty($v)) { $default } else { $v } }

$quant = Get-Opt 'MOSAIC_QUANT' 'Q4_K_M'
$dir   = Get-Opt 'MOSAIC_DIR' (Join-Path $HOME 'mistral-mosaic')
$ctx   = Get-Opt 'MOSAIC_CTX' '4096'
$port  = Get-Opt 'MOSAIC_PORT' '8080'
$build = Get-Opt 'MOSAIC_BUILD' 'auto'
$tag   = Get-Opt 'MOSAIC_TAG' ''
$ngl   = Get-Opt 'MOSAIC_NGL' ''
$repo  = 'Eureka-COM/llama.cpp-mosaic'
$which = Get-Opt 'MOSAIC_MODEL' 'instruct'
switch ($which) {
    'instruct' { $model = 'Eureka-COM/MistralMosaic-24B-Instruct-GGUF' }
    'v2'       { $model = 'Eureka-COM/MistralMosaic-24B-v2-GGUF' }
    default    { throw 'MOSAIC_MODEL must be instruct or v2' }
}

if ($build -eq 'auto') {
    $build = 'cpu'
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        $head = (& nvidia-smi) -join "`n"
        # older drivers print "CUDA Version: 12.8", newer ones "CUDA UMD Version: 13.4"
        if ($head -match 'CUDA (UMD )?Version:\s*([0-9]+)\.([0-9]+)') {
            $major = [int]$Matches[2]; $minor = [int]$Matches[3]
            # a CUDA 13.x driver runs the CUDA 13.5 build (minor version compatibility)
            if ($major -ge 13) { $build = 'cuda-13.5' } elseif ($major -eq 12 -and $minor -ge 4) { $build = 'cuda-12.4' }
        }
    }
}
Write-Host "build: $build"

if ($tag -eq '') {
    $rel = Invoke-RestMethod "https://api.github.com/repos/$repo/releases/latest"
} else {
    $rel = Invoke-RestMethod "https://api.github.com/repos/$repo/releases/tags/$tag"
}
$asset = $rel.assets | Where-Object { $_.name -like "*-bin-win-$build-x64.zip" } | Select-Object -First 1
if (-not $asset) { throw "no package for $build in release $($rel.tag_name)" }

$bin = Join-Path $dir "bin-$($rel.tag_name)-$build"
$exe = Join-Path $bin 'llama-server.exe'
if (-not (Test-Path $exe)) {
    New-Item -ItemType Directory -Force $dir | Out-Null
    $zip = Join-Path $dir $asset.name
    Write-Host "download: $($asset.name) ($([int]($asset.size / 1MB)) MB)"
    Invoke-WebRequest $asset.browser_download_url -OutFile $zip
    Expand-Archive -Force $zip $bin
    Remove-Item $zip
}

$env:LLAMA_CACHE = Join-Path $dir 'models'
# without -ngl, llama.cpp puts as many layers on the GPU as fit (Q8_0 and Q6_K do not fit whole in 32 GB)
$extra = @()
if ($build -eq 'cpu') { $extra = @('-ngl', '0') } elseif ($ngl -ne '') { $extra = @('-ngl', $ngl) }
Write-Host "model: ${model}:$quant (the first run downloads it into $env:LLAMA_CACHE)"
Write-Host "open http://localhost:$port when the server says it is listening. Stop with Ctrl+C."
if ($which -eq 'v2') { Write-Host "MistralMosaic-24B-v2 is a base model: it continues text and does not follow chat instructions." }
& $exe -hf "${model}:$quant" -c $ctx @extra -fa on --jinja --port $port
