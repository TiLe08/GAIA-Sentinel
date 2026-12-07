param(
  [Parameter(Mandatory = $true)]
  [string]$InstallDir
)

$ErrorActionPreference = 'Stop'
$DefaultRepo = 'TiLe08/GAIA-Sentinel'
$DefaultBranch = 'main'

function Write-Banner {
  Write-Host '============================================================' -ForegroundColor Cyan
  Write-Host '  Gaia Sentinel - Local Update Utility for Windows' -ForegroundColor Cyan
  Write-Host '============================================================' -ForegroundColor Cyan
  Write-Host "Install folder : $InstallDir"
  Write-Host 'Preserved      : .\data\ (SQLite database), .\.env, .\.gaia-repo, .\.gaia-token'
  Write-Host ''
}

function Normalize-RepoSlug([string]$Raw) {
  if ([string]::IsNullOrWhiteSpace($Raw)) { return '' }
  $slug = $Raw.Trim()
  $slug = $slug -replace '^https?://github\.com/', ''
  $slug = $slug -replace '\.git$', ''
  $slug = $slug.TrimEnd('/')
  return $slug
}

function Get-GitHubToken([string]$TokenFile) {
  if (-not [string]::IsNullOrWhiteSpace($env:GITHUB_TOKEN)) {
    return $env:GITHUB_TOKEN.Trim()
  }
  if (Test-Path -LiteralPath $TokenFile) {
    $saved = Get-Content -LiteralPath $TokenFile -Raw -ErrorAction SilentlyContinue
    if (-not [string]::IsNullOrWhiteSpace($saved)) {
      return $saved.Trim()
    }
  }
  $ghCmd = Get-Command gh -ErrorAction SilentlyContinue
  if ($ghCmd) {
    try {
      $ghToken = & gh auth token 2>$null
      if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($ghToken)) {
        return $ghToken.Trim()
      }
    } catch {
      # gh not authenticated; ignore
    }
  }
  return ''
}

function Download-RepoZip([string]$RepoSlug, [string]$Branch, [string]$OutFile, [string]$Token) {
  $headers = @{
    'User-Agent' = 'GaiaSentinel-Updater/1.1'
  }
  if (-not [string]::IsNullOrWhiteSpace($Token)) {
    # GitHub API zipball endpoint supports authenticated private repository downloads
    $url = "https://api.github.com/repos/$RepoSlug/zipball/$Branch"
    $headers['Authorization'] = "Bearer $Token"
    $headers['Accept'] = 'application/vnd.github+json'
    Write-Host "Downloading (authenticated) : $url"
  } else {
    $url = "https://github.com/$RepoSlug/archive/refs/heads/$Branch.zip"
    Write-Host "Downloading                 : $url"
  }
  Invoke-WebRequest -Uri $url -OutFile $OutFile -Headers $headers -UseBasicParsing
}

function Get-HttpStatusCode($ExceptionObj) {
  try {
    if ($ExceptionObj.Response -and $ExceptionObj.Response.StatusCode) {
      return [int]$ExceptionObj.Response.StatusCode
    }
  } catch {
    # ignore
  }
  return 0
}

try {
  $InstallDir = (Resolve-Path -LiteralPath $InstallDir).Path
  Set-Location -LiteralPath $InstallDir
  Write-Banner

  # Ensure TLS 1.2 is enabled for GitHub HTTPS downloads on Windows PowerShell 5.1
  [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

  if (Test-Path -LiteralPath (Join-Path $InstallDir '.git')) {
    Write-Host '[Mode: Git Repository Detected]' -ForegroundColor Green
    $gitCmd = Get-Command git -ErrorAction SilentlyContinue
    if (-not $gitCmd) {
      throw '.git directory exists, but git is not installed in PATH.'
    }

    Write-Host 'Fetching latest commits from GitHub...'
    & git pull --ff-only
    if ($LASTEXITCODE -ne 0) {
      throw 'git pull --ff-only failed. If you edited tracked files locally, run: git stash ; git pull ; git stash pop'
    }
  } else {
    Write-Host '[Mode: GitHub ZIP Snapshot Update]' -ForegroundColor Green

    $repoFile = Join-Path $InstallDir '.gaia-repo'
    $tokenFile = Join-Path $InstallDir '.gaia-token'
    $repoSlug = $DefaultRepo

    if (Test-Path -LiteralPath $repoFile) {
      $saved = (Get-Content -LiteralPath $repoFile -Raw -ErrorAction SilentlyContinue)
      $normalized = Normalize-RepoSlug $saved
      if ($normalized -match '^[^/\s]+/[^/\s]+$') {
        $repoSlug = $normalized
      }
    }

    Write-Host "Repository     : https://github.com/$repoSlug (branch: $DefaultBranch)"

    $token = Get-GitHubToken $tokenFile
    $tmpDir = Join-Path $env:TEMP ('gaia_sentinel_update_' + [Guid]::NewGuid().ToString('N'))
    $zipPath = Join-Path $tmpDir 'update.zip'
    New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

    try {
      try {
        Download-RepoZip -RepoSlug $repoSlug -Branch $DefaultBranch -OutFile $zipPath -Token $token
      } catch {
        $status = Get-HttpStatusCode $_.Exception
        if ($status -eq 404 -or $status -eq 401 -or $status -eq 403) {
          Write-Host ''
          Write-Host "[INFO] GitHub returned HTTP $status for https://github.com/$repoSlug." -ForegroundColor Yellow
          Write-Host 'If this repository is PRIVATE, GitHub requires a Personal Access Token (PAT) for ZIP downloads.' -ForegroundColor Yellow
          Write-Host 'Tip: Create a fine-grained read-only Contents token at https://github.com/settings/tokens' -ForegroundColor Gray
          Write-Host '     (Or use git clone instead of ZIP so Windows Git Credential Manager signs in automatically.)' -ForegroundColor Gray
          Write-Host ''
          $entered = Read-Host 'Paste GitHub Token (saved locally to .gaia-token, or press Enter to cancel)'
          if ([string]::IsNullOrWhiteSpace($entered)) {
            throw "GitHub returned HTTP $status (private repository requires authentication or making the repo public)."
          }
          $token = $entered.Trim()
          Set-Content -LiteralPath $tokenFile -Value $token -Encoding ASCII
          Write-Host 'Saved token locally to .gaia-token (gitignored & preserved across updates). Retrying...' -ForegroundColor Cyan
          Download-RepoZip -RepoSlug $repoSlug -Branch $DefaultBranch -OutFile $zipPath -Token $token
        } else {
          throw
        }
      }

      Write-Host 'Extracting archive...'
      Expand-Archive -Path $zipPath -DestinationPath $tmpDir -Force

      $extracted = Get-ChildItem -LiteralPath $tmpDir -Directory | Select-Object -First 1
      if (-not $extracted) {
        throw 'Downloaded GitHub archive contained no root folder.'
      }

      $preserve = @('data', '.env', '.gaia-repo', '.gaia-token', 'node_modules', 'update-error.log')
      $items = Get-ChildItem -LiteralPath $extracted.FullName -Force

      Write-Host 'Updating application files (preserving data/, .env, and .gaia-token)...'
      foreach ($item in $items) {
        if ($preserve -contains $item.Name) { continue }
        $dest = Join-Path $InstallDir $item.Name
        if ($item.PSIsContainer) {
          if (Test-Path -LiteralPath $dest) {
            Remove-Item -LiteralPath $dest -Recurse -Force
          }
          Copy-Item -LiteralPath $item.FullName -Destination $dest -Recurse -Force
        } else {
          Copy-Item -LiteralPath $item.FullName -Destination $dest -Force
        }
      }

      Write-Host '[OK] Source files updated cleanly.' -ForegroundColor Green
    } finally {
      if (Test-Path -LiteralPath $tmpDir) {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
      }
    }
  }

  Write-Host ''
  Write-Host 'Syncing dependencies with npm install...' -ForegroundColor Cyan
  $npmCmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
  if (-not $npmCmd) {
    $npmCmd = Get-Command npm -ErrorAction SilentlyContinue
  }
  if (-not $npmCmd) {
    throw 'npm was not found in PATH. Install Node.js 22.13+ from https://nodejs.org/'
  }

  & $npmCmd.Source install
  if ($LASTEXITCODE -ne 0) {
    throw "npm install exited with code $LASTEXITCODE."
  }

  Write-Host ''
  Write-Host '============================================================' -ForegroundColor Green
  Write-Host '  Update Complete! Your SQLite database and .env are intact.' -ForegroundColor Green
  Write-Host '  Run start-windows.bat to launch Gaia Sentinel.' -ForegroundColor Green
  Write-Host '============================================================' -ForegroundColor Green
  exit 0
} catch {
  $errText = $_.Exception.Message
  $errDetail = ($_ | Out-String)
  $logPath = Join-Path $InstallDir 'update-error.log'
  try {
    @(
      "Gaia Sentinel Update Error ($(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))"
      "InstallDir: $InstallDir"
      "Message: $errText"
      ''
      $errDetail
    ) | Set-Content -LiteralPath $logPath -Encoding UTF8
  } catch {
    # Ignore log write errors if directory is read-only
  }

  Write-Host ''
  Write-Host '============================================================' -ForegroundColor Red
  Write-Host '  [ERROR] Gaia Sentinel update failed!' -ForegroundColor Red
  Write-Host '============================================================' -ForegroundColor Red
  Write-Host $errText -ForegroundColor Yellow
  Write-Host ''
  Write-Host "Full error details saved to: $logPath" -ForegroundColor Gray
  exit 1
}
