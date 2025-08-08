#!/bin/bash

# llamacpp-rerankers - BGE Reranker Models
# Wrapper for BGE (BAAI General Embedding) reranker models using llama.cpp

set -eo pipefail

# Script directory and project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Source utilities
source "$PROJECT_ROOT/utils/common.sh"
source "$PROJECT_ROOT/utils/server_utils.sh"
source "$PROJECT_ROOT/utils/json_parser.sh"

# Model-specific configuration
MODEL_FAMILY="bge"
AVAILABLE_MODELS=(
    "bge-base"
    "bge-large"
    "bge-v2-m3"
    "bge-v2-gemma"
)

# Get model path for BGE models
get_bge_model_path() {
    local model="$1"
    case "$model" in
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
        *)
            echo "bge-reranker-v2-m3-Q4_K_M.gguf"  # default
            ;;
    esac
}

# Default model if none specified
DEFAULT_MODEL="bge-v2-m3"

# Usage information
usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Test BGE (BAAI General Embedding) reranker models using llama.cpp server.

OPTIONS:
    --test-file FILE        Path to JSON test file
    --query QUERY          Query string (alternative to test file)
    --documents DOC1 DOC2  Document strings (used with --query)
    --model MODEL          BGE model variant (default: $DEFAULT_MODEL)
                          Available: ${AVAILABLE_MODELS[*]}
    --top-k N             Number of top results to return (default: 3)
    --port PORT           Server port (default: random)
    --timeout TIMEOUT     Server timeout in seconds (default: 30)
    --benchmark           Run performance benchmark
    --keep-server         Keep server running after test
    --debug               Enable debug output
    -h, --help           Show this help message

EXAMPLES:
    # Test with JSON file using BGE v2-m3 (recommended)
    $0 --test-file test_data/test_ml.json --model bge-v2-m3

    # Test with direct query using large model
    $0 --query "machine learning" --documents "AI is cool" "ML models" --model bge-large

    # Benchmark all BGE models
    $0 --benchmark --test-file test_data/test_simple.json

MODEL DETAILS:
    bge-base        - Basic BGE reranker, good balance of speed/accuracy
    bge-large       - Larger model, better accuracy but slower
    bge-v2-m3       - Latest v2 model, multilingual support (recommended)
    bge-v2-gemma    - Gemma-based v2 model, experimental

NOTES:
    - Requires GGUF models in /Users/khs/Downloads/rerankers/
    - bge-v2-m3 is recommended for most use cases
    - Server is started automatically and cleaned up after use
EOF
}

# Get model path for BGE models
# Get full model path for BGE models
get_bge_full_model_path() {
    local model_name="$1"
    local base_path="${MODELS_PATH:-/Users/khs/Downloads/rerankers}"
    local filename
    
    filename=$(get_bge_model_path "$model_name")
    echo "$base_path/$filename"
}

# Test specific BGE model
test_bge_model() {
    local model_name="$1"
    local query="$2"
    local documents=("${@:3}")
    local top_k="${TOP_K:-3}"
    local port="${PORT:-$(find_available_port 8080)}"
    
    log_info "Testing BGE model: $model_name"
    
    # Get model path
    local model_path
    model_path=$(get_bge_full_model_path "$model_name")
    
    if [[ ! -f "$model_path" ]]; then
        log_error "Model file not found: $model_path"
        return 1
    fi
    
    # Start server
    # Start server
    if ! start_llama_server "$model_path" "$port" "${TIMEOUT:-30}"; then
        log_error "Failed to start server for $model_name"
        return 1
    fi
    
    # Ensure cleanup
    trap "stop_llama_server $port" EXIT
    
    # Wait for server
    if ! wait_for_server "$port" "${TIMEOUT:-30}"; then
        log_error "Server failed to start for $model_name"
        return 1
    fi
    
    # Run reranking test
    log_info "Running reranking test..."
    if rerank_with_server "$port" "$query" "$top_k" "${documents[@]}"; then
        log_success "BGE $model_name test completed successfully"
    else
        log_error "BGE $model_name test failed"
        return 1
    fi
    
    # Clean up server unless requested to keep
    if [[ "${KEEP_SERVER:-false}" != "true" ]]; then
        stop_llama_server "$port"
        trap - EXIT
    else
        log_info "Server kept running on port $port"
        log_info "Use 'stop_llama_server $port' to stop the server"
    fi
    
    return 0
}

# Benchmark BGE models
benchmark_bge_models() {
    local query="$1"
    local documents=("${@:2}")
    local results=()
    
    log_info "Benchmarking BGE reranker models..."
    
    for model in "${AVAILABLE_MODELS[@]}"; do
        log_info "Benchmarking $model..."
        
        local model_path
        model_path=$(get_bge_full_model_path "$model")
        
        if [[ ! -f "$model_path" ]]; then
            log_warn "Skipping $model - model file not found: $model_path"
            continue
        fi
        
        local start_time=$(date +%s.%N)
        
        if test_bge_model "$model" "$query" "${documents[@]}" >/dev/null 2>&1; then
            local end_time=$(date +%s.%N)
            local duration=$(echo "$end_time - $start_time" | bc -l)
            results+=("$model:$duration")
            log_success "BGE $model: ${duration}s"
        else
            log_error "BGE $model: FAILED"
            results+=("$model:FAILED")
        fi
    done
    
    # Print benchmark summary
    echo ""
    echo "=========================================="
    echo "BGE RERANKER BENCHMARK RESULTS"
    echo "=========================================="
    
    local successful=()
    local failed=()
    
    for result in "${results[@]}"; do
        local model="${result%:*}"
        local time="${result#*:}"
        
        if [[ "$time" == "FAILED" ]]; then
            failed+=("$model")
        else
            successful+=("$model:$time")
        fi
    done
    
    # Sort successful results by time
    if [[ ${#successful[@]} -gt 0 ]]; then
        echo ""
        echo "Successful tests (fastest to slowest):"
        printf '%s\n' "${successful[@]}" | sort -t: -k2 -n | while IFS=: read -r model time; do
            printf "  %-20s %8.4f seconds\n" "$model" "$time"
        done
    fi
    
    # List failed tests
    if [[ ${#failed[@]} -gt 0 ]]; then
        echo ""
        echo "Failed tests:"
        for model in "${failed[@]}"; do
            echo "  $model"
        done
    fi
    
    echo "=========================================="
}

# Main function
main() {
    local model="$DEFAULT_MODEL"
    local query=""
    local documents=()
    local test_file=""
    local benchmark=false
    local keep_server=false
    
    # Parse arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            --test-file)
                test_file="$2"
                shift 2
                ;;
            --query)
                query="$2"
                shift 2
                ;;
            --documents)
                shift
                while [[ $# -gt 0 ]] && [[ "${1:0:1}" != "-" ]]; do
                    documents+=("$1")
                    shift
                done
                ;;
            --model)
                model="$2"
                shift 2
                ;;
            --top-k)
                TOP_K="$2"
                shift 2
                ;;
            --port)
                PORT="$2"
                shift 2
                ;;
            --timeout)
                TIMEOUT="$2"
                shift 2
                ;;
            --benchmark)
                benchmark=true
                shift
                ;;
            --keep-server)
                KEEP_SERVER=true
                shift
                ;;
            --debug)
                DEBUG=true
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
    
    # Validate BGE model
    local model_found=false
    for available_model in "${AVAILABLE_MODELS[@]}"; do
        if [[ "$model" == "$available_model" ]]; then
            model_found=true
            break
        fi
    done
    
    if [[ "$model_found" == false ]]; then
        log_error "Invalid BGE model: $model"
        log_info "Available models: ${AVAILABLE_MODELS[*]}"
        exit 1
    fi
    
    # Get query and documents
    if [[ -n "$test_file" ]]; then
        if [[ ! -f "$test_file" ]]; then
            log_error "Test file not found: $test_file"
            exit 1
        fi
        
        # Parse JSON test file
        query=$(parse_query_from_json "$test_file")
        
        # Parse documents into array
        local doc_index=0
        while IFS= read -r doc; do
            documents[$doc_index]="$doc"
            doc_index=$((doc_index + 1))
        done < <(parse_documents_from_json "$test_file")
        
    elif [[ -n "$query" ]] && [[ ${#documents[@]} -gt 0 ]]; then
        # Use provided query and documents
        :
    else
        log_error "Either --test-file or both --query and --documents must be provided"
        usage >&2
        exit 1
    fi
    
    # Check dependencies
    if ! check_dependencies; then
        exit 1
    fi
    
    # Run benchmark or single test
    if [[ "$benchmark" == true ]]; then
        benchmark_bge_models "$query" "${documents[@]}"
    else
        test_bge_model "$model" "$query" "${documents[@]}"
    fi
    
    return 0
}

# Script execution
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
