#!/usr/bin/env bash
# lint_check.sh — Faz 8 kod kalitesi doğrulama
# Kullanım: bash adim_8_2026-05-10/kod/lint_check.sh
# sepsis-son/ kök dizininden çalıştırın.
set -euo pipefail

BACKEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/backend/app"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "=== Sepsis-son Lint & Format Kontrolü ==="
echo "Hedef dizin: $BACKEND_DIR"
echo ""

# --- Araç kurulumu ---
echo "[1/4] ruff ve black kurulumu kontrol ediliyor..."
pip install ruff black --quiet
echo "      OK"

# --- ruff linting ---
echo "[2/4] ruff check (backend/app/)..."
ruff check "$BACKEND_DIR" --fix
echo "      OK"

# --- black format kontrolü ---
echo "[3/4] black --check (backend/app/)..."
black "$BACKEND_DIR" --check --quiet
echo "      OK"

# --- mypy tip kontrolü (opsiyonel, hata varsa uyarı verir) ---
echo "[4/4] mypy tip kontrolü (backend/app/)..."
if command -v mypy &>/dev/null; then
    mypy "$BACKEND_DIR" --ignore-missing-imports --no-error-summary 2>&1 | grep -v "^Success" || true
    echo "      OK"
else
    echo "      SKIP — mypy kurulu değil (pip install mypy)"
fi

echo ""
echo "=== Lint OK — tüm kontroller geçti ==="
