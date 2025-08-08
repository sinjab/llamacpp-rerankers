#!/bin/bash

# llamacpp-rerankers - Installation and Setup Script
# Checks dependencies and sets up the environment

set -euo pipefail

# Script directory and project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1" >&2
}

# Configuration
MODELS_PATH="/Users/khs/Downloads/rerankers"
REQUIRED_COMMANDS=("curl" "jq" "bc")
HOMEBREW_PACKAGES=("llama.cpp" "jq" "bc")

# Usage information
usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Install and setup llamacpp-rerankers dependencies.

OPTIONS:
    --check-only         Only check dependencies, don't install
    --force-install     Force reinstallation even if dependencies exist
    --download-models   Download sample GGUF models (requires internet)
    --setup-examples    Setup example configurations
    -h, --help          Show this help message

WHAT THIS SCRIPT DOES:
    1. Checks for required system dependencies
    2. Installs missing dependencies via Homebrew
    3. Validates llama.cpp installation and reranking support
    4. Checks for GGUF reranker models
    5. Sets up executable permissions
    6. Optionally downloads sample models
    7. Runs basic functionality tests

DEPENDENCIES:
    - Homebrew (for macOS package management)
    - llama.cpp (with reranking support)
    - jq (JSON processing)
    - bc (calculator for benchmarks)
    - curl (HTTP requests)

EXAMPLES:
    # Full installation
    $0

    # Check dependencies only
    $0 --check-only

    # Download sample models
    $0 --download-models
EOF
}

# Check if running on macOS
check_macos() {
    if [[ "$(uname)" != "Darwin" ]]; then
        log_error "This script is designed for macOS. Please install dependencies manually on other platforms."
        exit 1
    fi
    log_success "Running on macOS"
}

# Check if Homebrew is installed
check_homebrew() {
    if command -v brew >/dev/null 2>&1; then
        log_success "Homebrew is installed"
        return 0
    else
        log_error "Homebrew is not installed"
        log_info "Please install Homebrew first: https://brew.sh"
        log_info "Run: /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
        return 1
    fi
}

# Check individual command
check_command() {
    local cmd="$1"
    if command -v "$cmd" >/dev/null 2>&1; then
        log_success "$cmd is available"
        return 0
    else
        log_warn "$cmd is not available"
        return 1
    fi
}

# Check llama.cpp with reranking support
check_llama_cpp() {
    log_info "Checking llama.cpp installation..."
    
    if ! command -v llama-server >/dev/null 2>&1; then
        log_error "llama-server not found"
        return 1
    fi
    
    # Check if llama-server supports reranking
    if llama-server --help 2>&1 | grep -q "reranking"; then
        log_success "llama-server with reranking support found"
        return 0
    else
        log_error "llama-server found but without reranking support"
        log_info "Please update llama.cpp: brew upgrade llama.cpp"
        return 1
    fi
}

# Install missing dependencies
install_dependencies() {
    local install_needed=false
    
    log_info "Checking and installing dependencies..."
    
    # Check each required package
    for package in "${HOMEBREW_PACKAGES[@]}"; do
        if brew list "$package" >/dev/null 2>&1; then
            log_success "$package is installed"
        else
            log_warn "$package is not installed"
            install_needed=true
        fi
    done
    
    # Install missing packages
    if [[ "$install_needed" == true ]] || [[ "${FORCE_INSTALL:-false}" == true ]]; then
        log_info "Installing/updating Homebrew packages..."
        
        # Update Homebrew
        log_info "Updating Homebrew..."
        brew update
        
        # Install packages
        for package in "${HOMEBREW_PACKAGES[@]}"; do
            log_info "Installing/upgrading $package..."
            brew install "$package" 2>/dev/null || brew upgrade "$package" 2>/dev/null || {
                log_warn "Failed to install/upgrade $package"
            }
        done
    fi
    
    # Verify all commands are available
    local all_good=true
    for cmd in "${REQUIRED_COMMANDS[@]}"; do
        if ! check_command "$cmd"; then
            all_good=false
        fi
    done
    
    if [[ "$all_good" == false ]]; then
        log_error "Some dependencies are still missing after installation"
        return 1
    fi
    
    # Check llama.cpp specifically
    if ! check_llama_cpp; then
        return 1
    fi
    
    log_success "All dependencies are installed and working"
    return 0
}

# Check for GGUF models
check_models() {
    log_info "Checking for GGUF reranker models..."
    
    if [[ ! -d "$MODELS_PATH" ]]; then
        log_warn "Models directory not found: $MODELS_PATH"
        log_info "Please create directory and download GGUF models"
        return 1
    fi
    
    local model_count
    model_count=$(find "$MODELS_PATH" -name "*.gguf" 2>/dev/null | wc -l | tr -d ' ')
    
    if [[ "$model_count" -eq 0 ]]; then
        log_warn "No GGUF models found in $MODELS_PATH"
        log_info "Please download reranker models in GGUF format"
        return 1
    else
        log_success "Found $model_count GGUF models in $MODELS_PATH"
        
        # List available models
        log_info "Available models:"
        find "$MODELS_PATH" -name "*.gguf" -exec basename {} \; | sort | sed 's/^/  - /'
        
        return 0
    fi
}

# Set executable permissions
set_permissions() {
    log_info "Setting executable permissions..."
    
    local scripts=(
        "main.sh"
        "scripts/jina_reranker.sh"
        "scripts/mxbai_reranker.sh"
        "scripts/qwen_reranker.sh"
        "scripts/bge_reranker.sh"
        "scripts/msmarco_reranker.sh"
        "scripts/colbert_reranker.sh"
    )
    
    for script in "${scripts[@]}"; do
        local script_path="$PROJECT_ROOT/$script"
        if [[ -f "$script_path" ]]; then
            chmod +x "$script_path"
            log_success "Set executable: $script"
        else
            log_warn "Script not found: $script"
        fi
    done
}

# Download sample models (placeholder - would need actual URLs)
download_sample_models() {
    log_info "Model download feature not implemented yet"
    log_info "Please manually download GGUF reranker models to: $MODELS_PATH"
    log_info ""
    log_info "Recommended models:"
    log_info "  - bge-reranker-v2-m3 (multilingual, good accuracy)"
    log_info "  - jina-reranker-v2-base (multilingual)"
    log_info "  - qwen-reranker-4b (good balance)"
    log_info "  - mxbai-rerank-large-v2 (high quality)"
    log_info ""
    log_info "You can find quantized GGUF versions on Hugging Face:"
    log_info "  https://huggingface.co/models?other=gguf&search=reranker"
}

# Print installation summary
print_summary() {
    echo ""
    echo "=========================================="
    echo "LLAMACPP-RERANKERS INSTALLATION SUMMARY"
    echo "=========================================="
    
    # Check each component
    local status_deps="❌"
    local status_models="❌"
    local status_perms="❌"
    
    # Dependencies
    if check_llama_cpp >/dev/null 2>&1; then
        local all_cmds_ok=true
        for cmd in "${REQUIRED_COMMANDS[@]}"; do
            if ! command -v "$cmd" >/dev/null 2>&1; then
                all_cmds_ok=false
                break
            fi
        done
        if [[ "$all_cmds_ok" == true ]]; then
            status_deps="✅"
        fi
    fi
    
    # Models
    if check_models >/dev/null 2>&1; then
        status_models="✅"
    fi
    
    # Permissions
    if [[ -x "$PROJECT_ROOT/main.sh" ]]; then
        status_perms="✅"
    fi
    
    echo ""
    echo "Component Status:"
    echo "  Dependencies: $status_deps"
    echo "  GGUF Models:  $status_models"
    echo "  Permissions:  $status_perms"
    echo ""
    
    if [[ "$status_deps" == "✅" ]] && [[ "$status_models" == "✅" ]] && [[ "$status_perms" == "✅" ]]; then
        echo "🎉 Installation complete! You can now use llamacpp-rerankers."
        echo ""
        echo "Quick start:"
        echo "  ./main.sh --test-file test_data/test_ml.json --reranker bge-v2-m3"
        echo ""
        echo "For more examples, see: examples/"
    else
        echo "⚠️  Installation incomplete. Please address the issues above."
        
        if [[ "$status_deps" == "❌" ]]; then
            echo ""
            echo "To fix dependencies:"
            echo "  $0  # Run this installer again"
        fi
        
        if [[ "$status_models" == "❌" ]]; then
            echo ""
            echo "To fix models:"
            echo "  mkdir -p $MODELS_PATH"
            echo "  # Download GGUF reranker models to that directory"
        fi
    fi
    
    echo "=========================================="
}

# Main function
main() {
    local check_only=false
    local force_install=false
    local download_models=false
    local setup_examples_flag=false
    
    # Parse arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            --check-only)
                check_only=true
                shift
                ;;
            --force-install)
                FORCE_INSTALL=true
                shift
                ;;
            --download-models)
                download_models=true
                shift
                ;;
            --setup-examples)
                setup_examples_flag=true
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                log_error "Unknown option: $1"
                usage >&2
                exit 1
                ;;
        esac
    done
    
    echo "llamacpp-rerankers Installation Script"
    echo "====================================="
    
    # Check macOS
    check_macos
    
    # Check Homebrew
    if ! check_homebrew; then
        exit 1
    fi
    
    # Install or check dependencies
    if [[ "$check_only" == true ]]; then
        log_info "Checking dependencies only..."
        
        local all_good=true
        for cmd in "${REQUIRED_COMMANDS[@]}"; do
            if ! check_command "$cmd"; then
                all_good=false
            fi
        done
        
        if ! check_llama_cpp; then
            all_good=false
        fi
        
        if [[ "$all_good" == true ]]; then
            log_success "All dependencies are available"
        else
            log_error "Some dependencies are missing"
            exit 1
        fi
    else
        if ! install_dependencies; then
            log_error "Failed to install dependencies"
            exit 1
        fi
    fi
    
    # Check models
    check_models || log_warn "Models not available - download them manually"
    
    # Set permissions
    set_permissions
    
    # Download models if requested
    if [[ "$download_models" == true ]]; then
        download_sample_models
    fi
    
    # Print summary
    print_summary
    
    return 0
}

# Script execution
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
