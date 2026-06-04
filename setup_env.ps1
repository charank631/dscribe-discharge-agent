# Setup script for Windows
# Run this once to set up the environment

Write-Host "Setting up Discharge Summary Agent environment..."

# Set UTF-8 encoding for terminal
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

# Check if .venv exists
if (-Not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment..."
    python -m venv .venv
}

# Activate and install
Write-Host "Installing dependencies..."
.\.venv\Scripts\pip install -r requirements.txt --quiet

# Create patient 1 if not exists
if (-Not (Test-Path "data/patient 1.pdf")) {
    Write-Host "Creating synthetic Patient 1 PDF..."
    .\.venv\Scripts\python.exe -m scripts.create_patient1
}

Write-Host ""
Write-Host "Setup complete!"
Write-Host ""
Write-Host "To run:"
Write-Host "  Quick demo (2 patients, 2 iterations): `$env:PYTHONIOENCODING='utf-8'; .\.venv\Scripts\python.exe demo.py"
Write-Host "  Full pipeline (Part 1 + Part 2):       `$env:PYTHONIOENCODING='utf-8'; .\.venv\Scripts\python.exe main.py"
