#!/bin/bash

# llamacpp-rerankers - MS MARCO Reranker Models
# Wrapper for MS MARCO MiniLM reranker models using llama.cpp

set -eo pipefail

# Script directory and project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Source utilities
source "$PROJECT_ROOT/utils/common.sh"
source "$PROJECT_ROOT/utils/server_utils.sh"
source "$PROJECT_ROOT/utils/json_parser.sh"

# Model-specific configuration
MODEL_FAMILY="msmarco"
AVAILABLE_MODELS=(
    "msmarco-l4"
    "msmarco-l12"
)

# Model path mappings
get_msmarco_model_filename() {
    local model="$1"
    case "$model" in
        "msmarco-l4")
            echo "ms-marco-MiniLM-L4-v2.Q4_K_M.gguf"
            ;;
        "msmarco-l12")
            echo "ms-marco-MiniLM-L12-v2.Q4_K_M.gguf"
            ;;
        *)
            return 1
            ;;
    esac
}

# Default model if none specified
DEFAULT_MODEL="msmarco-l12"

# Usage information
usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Test MS MARCO MiniLM reranker models using llama.cpp server.

OPTIONS:
    --test-file FILE        Path to JSON test file
    --query QUERY          Query string (alternative to test file)
    --documents DOC1 DOC2  Document strings (used with --query)
    --model MODEL          MS MARCO model variant (default: $DEFAULT_MODEL)
                          Available: ${AVAILABLE_MODELS[*]}
    --top-k N             Number of top results to return (default: 3)
    --port PORT           Server port (default: random)
    --timeout TIMEOUT     Server timeout in seconds (default: 30)
    --benchmark           Run performance benchmark
    --keep-server         Keep server running after test
    --debug               Enable debug output
    -h, --help           Show this help message

EXAMPLES:
    # Test with JSON file using L12 (recommended)
    $0 --test-file test_data/test_ml.json --model msmarco-l12

    # Test with direct query using L4
    $0 --query "machine learning" --documents "AI is cool" "ML models" --model msmarco-l4

    # Benchmark both MS MARCO models
    $0 --benchmark --test-file test_data/test_simple.json

MODEL DETAILS:
    msmarco-l4      - 4-layer MiniLM, faster but less accurate
    msmarco-l12     - 12-layer MiniLM, slower but more accurate (recommended)

NOTES:
    - Requires GGUF models in /Users/khs/Downloads/rerankers/
    - Models trained on MS MARCO dataset for passage ranking
    - msmarco-l12 is recommended for better accuracy
    - Server is started automatically and cleaned up after use
EOF
}

# Get full model path
get_msmarco_full_model_path() {
    local model_name="$1"
    local base_path="${MODELS_PATH:-/Users/khs/Downloads/rerankers}"
    local filename
    filename=$(get_msmarco_model_filename "$model_name") || return 1
    echo "$base_path/$filename"
}

# Test specific MS MARCO model
test_msmarco_model() {
    local model_name="$1"
    local query="$2"
    local documents=("${@:3}")
    local top_k="${TOP_K:-3}"
    local port="${PORT:-$(find_available_port 8080)}"
    
    log_info "Testing MS MARCO model: $model_name"
    
    # Get model path
    local model_path
    model_path=$(get_msmarco_full_model_path "$model_name")
    
    if [[ ! -f "$model_path" ]]; then
        log_error "Model file not found: $model_path"
        return 1
    fi
    
    # Start server (MS MARCO supports rank pooling; default is rank)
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
        log_success "MS MARCO $model_name test completed successfully"
    else
        log_error "MS MARCO $model_name test failed"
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

# Benchmark MS MARCO models
benchmark_msmarco_models() {
    local query="$1"
    local documents=("${@:2}")
    local results=()
    
    log_info "Benchmarking MS MARCO reranker models..."
    
    for model in "${AVAILABLE_MODELS[@]}"; do
        log_info "Benchmarking $model..."
        
        local model_path
        model_path=$(get_msmarco_full_model_path "$model")
        
        if [[ ! -f "$model_path" ]]; then
            log_warning "Skipping $model - model file not found: $model_path"
            continue
        fi
        
        local start_time=$(date +%s.%N)
        
        if test_msmarco_model "$model" "$query" "${documents[@]}" >/dev/null 2>&1; then
            local end_time=$(date +%s.%N)
            local duration=$(echo "$end_time - $start_time" | bc -l)
            results+=("$model:$duration")
            log_success "MS MARCO $model: ${duration}s"
        else
            log_error "MS MARCO $model: FAILED"
            results+=("$model:FAILED")
        fi
    done
    
    # Print benchmark summary
    echo ""
    echo "=========================================="
    echo "MS MARCO RERANKER BENCHMARK RESULTS"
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
    
    # Validate MS MARCO model
    local model_found=false
    for available_model in "${AVAILABLE_MODELS[@]}"; do
        if [[ "$model" == "$available_model" ]]; then
            model_found=true
            break
        fi
    done
    
    if [[ "$model_found" == false ]]; then
        log_error "Invalid MS MARCO model: $model"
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
        benchmark_msmarco_models "$query" "${documents[@]}"
    else
        test_msmarco_model "$model" "$query" "${documents[@]}"
    fi
    
    return 0
}

# Script execution
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
