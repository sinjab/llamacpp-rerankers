#!/bin/bash

# Common utility functions for llamacpp-rerankers

# Color definitions for logging
readonly RED='\033[0;31m'
readonly GREEN='\033[0;32m'
readonly YELLOW='\033[1;33m'
readonly BLUE='\033[0;34m'
readonly NC='\033[0m' # No Color

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $*" >&2
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $*" >&2
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $*" >&2
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $*" >&2
}

log_debug() {
    if [[ "${DEBUG:-false}" == "true" ]]; then
        echo -e "${YELLOW}[DEBUG]${NC} $*" >&2
    fi
}

# Check if a command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Check all required dependencies
check_dependencies() {
    local missing=()
    
    if ! command_exists "llama-server"; then
        missing+=("llama-server (install via: brew install llama.cpp)")
    fi
    
    if ! command_exists "llama-cli"; then
        missing+=("llama-cli (install via: brew install llama.cpp)")
    fi
    
    if ! command_exists "jq"; then
        missing+=("jq (install via: brew install jq)")
    fi
    
    if ! command_exists "bc"; then
        missing+=("bc (install via: brew install bc)")
    fi
    
    if ! command_exists "curl"; then
        missing+=("curl (usually pre-installed)")
    fi
    
    if [[ ${#missing[@]} -gt 0 ]]; then
        log_error "Missing dependencies:"
        for dep in "${missing[@]}"; do
            log_error "  - $dep"
        done
        return 1
    fi
    
    return 0
}

# Validate top-k parameter
validate_top_k() {
    local top_k="$1"
    
    if ! [[ "$top_k" =~ ^[0-9]+$ ]] || [[ "$top_k" -lt 1 ]]; then
        log_error "Invalid top-k value: $top_k (must be a positive integer)"
        return 1
    fi
    
    return 0
}

# Get reranker display name
get_reranker_name() {
    local model="$1"
    
    case "$model" in
        "jina-tiny")
            echo "Jina Reranker v1 Tiny EN"
            ;;
        "jina-v2")
            echo "Jina Reranker v2 Base Multilingual"
            ;;
        "jina-m0")
            echo "Jina Reranker M0"
            ;;
        "mxbai")
            echo "MixedBread AI Reranker v2"
            ;;
        "qwen-0.6b")
            echo "Qwen Reranker 0.6B"
            ;;
        "qwen-4b")
            echo "Qwen Reranker 4B"
            ;;
        "qwen-8b")
            echo "Qwen Reranker 8B"
            ;;
        "msmarco-l12")
            echo "MS MARCO MiniLM L12 v2"
            ;;
        "msmarco-l4")
            echo "MS MARCO MiniLM L4 v2"
            ;;
        "bge-base")
            echo "BGE Reranker Base"
            ;;
        "bge-large")
            echo "BGE Reranker Large"
            ;;
        "bge-v2-m3")
            echo "BGE Reranker V2-M3"
            ;;
        "bge-v2-gemma")
            echo "BGE Reranker V2-Gemma"
            ;;
        "colbert")
            echo "ColBERT v2.0"
            ;;
        *)
            echo "Unknown Model: $model"
            ;;
    esac
}

# Get GGUF model filename for a given reranker
get_model_filename() {
    local model="$1"
    
    case "$model" in
        "jina-tiny")
            echo "jina-reranker-v1-tiny-en-Q4_K_M.gguf"
            ;;
        "jina-v2")
            echo "jina-reranker-v2-base-multilingual-Q4_K_M.gguf"
            ;;
        "jina-m0")
            echo "jina-reranker-m0-Q4_K_M.gguf"
            ;;
        "mxbai")
            echo "mxbai-rerank-large-v2-Q4_K_M.gguf"
            ;;
        "qwen-0.6b")
            echo "Qwen3-Reranker-0.6B.Q4_K_M.gguf"
            ;;
        "qwen-4b")
            echo "Qwen3-Reranker-4B.Q4_K_M.gguf"
            ;;
        "qwen-8b")
            echo "Qwen3-Reranker-8B.Q4_K_M.gguf"
            ;;
        "msmarco-l12")
            echo "ms-marco-MiniLM-L12-v2.Q4_K_M.gguf"
            ;;
        "msmarco-l4")
            echo "ms-marco-MiniLM-L4-v2.Q4_K_M.gguf"
            ;;
        "bge-base")
            echo "bge-reranker-base-q4_k_m.gguf"
            ;;
        "bge-large")
            echo "bge-reranker-large-q4_k_m.gguf"
            ;;
        "bge-v2-m3")
            echo "bge-reranker-v2-m3-Q4_K_M.gguf"
            ;;
        "bge-v2-gemma")
            echo "bge-reranker-v2-gemma.Q4_K_M.gguf"
            ;;
        "colbert")
            echo "colbertv2.0.Q4_K_M.gguf"
            ;;
        *)
            log_error "Unknown model: $model"
            return 1
            ;;
    esac
}

# Validate that model file exists
validate_model_file() {
    local model="$1"
    local models_path="${MODELS_PATH:-/Users/khs/Downloads/rerankers}"
    
    local filename
    if ! filename=$(get_model_filename "$model"); then
        return 1
    fi
    
    local full_path="$models_path/$filename"
    
    if [[ ! -f "$full_path" ]]; then
        log_error "Model file not found: $full_path"
        log_info "Available models in $models_path:"
        if [[ -d "$models_path" ]]; then
            ls -la "$models_path"/*.gguf 2>/dev/null || log_warning "No .gguf files found"
        fi
        return 1
    fi
    
    log_debug "Model file found: $full_path"
    return 0
}

# Format timing output
format_time() {
    local seconds="$1"
    
    if command -v bc >/dev/null 2>&1; then
        printf "%.3fs" "$(echo "$seconds" | bc)"
    else
        printf "%.0fs" "$seconds"
    fi
}

# Check if port is available
is_port_available() {
    local port="$1"
    
    if command -v nc >/dev/null 2>&1; then
        ! nc -z localhost "$port" >/dev/null 2>&1
    else
        ! lsof -Pi :"$port" -sTCP:LISTEN -t >/dev/null 2>&1
    fi
}

# Wait for server to be ready
wait_for_server() {
    local port="$1"
    local timeout="${2:-30}"
    local start_time=$(date +%s)
    
    log_info "Waiting for server on port $port..."
    
    while true; do
        if curl -s "http://localhost:$port/health" >/dev/null 2>&1; then
            log_success "Server is ready on port $port"
            return 0
        fi
        
        local current_time=$(date +%s)
        local elapsed=$((current_time - start_time))
        
        if [[ $elapsed -ge $timeout ]]; then
            log_error "Server failed to start within ${timeout}s"
            return 1
        fi
        
        sleep 1
    done
}
