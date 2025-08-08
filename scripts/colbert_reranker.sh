#!/bin/bash

# llamacpp-rerankers - ColBERT Reranker Model
# Wrapper for ColBERT v2.0 reranker model using llama.cpp

set -eo pipefail

# Script directory and project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Source utilities
source "$PROJECT_ROOT/utils/common.sh"
source "$PROJECT_ROOT/utils/server_utils.sh"
source "$PROJECT_ROOT/utils/json_parser.sh"

# Model configuration
MODEL_NAME="colbert"
MODEL_FILE="colbertv2.0.Q4_K_M.gguf"
MODEL_PATH="/Users/khs/Downloads/rerankers/$MODEL_FILE"

# Usage information
usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Test ColBERT v2.0 reranker model using llama.cpp server.

OPTIONS:
    --test-file FILE        Path to JSON test file
    --query QUERY          Query string (alternative to test file)
    --documents DOC1 DOC2  Document strings (used with --query)
    --top-k N             Number of top results to return (default: 3)
    --port PORT           Server port (default: random)
    --timeout TIMEOUT     Server timeout in seconds (default: 30)
    --benchmark           Run performance benchmark
    --keep-server         Keep server running after test
    --debug               Enable debug output
    -h, --help           Show this help message

EXAMPLES:
    # Test with JSON file
    $0 --test-file test_data/test_ml.json

    # Test with direct query
    $0 --query "machine learning" --documents "AI is cool" "ML models" "Deep learning"

    # Run benchmark
    $0 --benchmark --test-file test_data/test_simple.json

ABOUT COLBERT:
    ColBERT (Contextualized Late Interaction over BERT) is a ranking model that uses
    late interaction between query and document representations. It provides a good
    balance between effectiveness and efficiency for document reranking tasks.

NOTES:
    - Requires colbertv2.0.Q4_K_M.gguf in /Users/khs/Downloads/rerankers/
    - ColBERT uses different architecture than traditional rerankers
    - Server is started automatically and cleaned up after use
    - Use --keep-server to manually manage server lifecycle
EOF
}

# Test ColBERT model
test_colbert_model() {
    local query="$1"
    local documents=("${@:2}")
    local top_k="${TOP_K:-3}"
    local port="${PORT:-$(find_available_port 8080)}"
    
    log_info "Testing ColBERT v2.0 reranker model"
    
    # Check model file
    if [[ ! -f "$MODEL_PATH" ]]; then
        log_error "Model file not found: $MODEL_PATH"
        log_info "Please ensure colbertv2.0.Q4_K_M.gguf is in /Users/khs/Downloads/rerankers/"
        return 1
    fi
    
    # Start server - disable rank pooling for ColBERT (incompatible)
    LLAMA_POOLING=""
    export LLAMA_POOLING
    if ! start_llama_server "$MODEL_PATH" "$port" "${TIMEOUT:-30}"; then
        log_error "Failed to start server for ColBERT model"
        return 1
    fi
    
    # Ensure cleanup
    trap "stop_llama_server $port" EXIT
    
    # Wait for server
    if ! wait_for_server "$port" "${TIMEOUT:-30}"; then
        log_error "Server failed to start for ColBERT model"
        return 1
    fi
    
    # Run reranking test
    log_info "Running reranking test..."
    if rerank_with_server "$port" "$query" "$top_k" "${documents[@]}"; then
        log_success "ColBERT reranker test completed successfully"
    else
        log_error "ColBERT reranker test failed"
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

# Benchmark ColBERT model
benchmark_colbert_model() {
    local query="$1"
    local documents=("${@:2}")
    
    log_info "Benchmarking ColBERT v2.0 reranker model..."
    
    if [[ ! -f "$MODEL_PATH" ]]; then
        log_error "Model file not found: $MODEL_PATH"
        return 1
    fi
    
    local start_time=$(date +%s.%N)
    
    if test_colbert_model "$query" "${documents[@]}" >/dev/null 2>&1; then
        local end_time=$(date +%s.%N)
        local duration=$(echo "$end_time - $start_time" | bc -l)
        
        echo ""
        echo "=========================================="
        echo "COLBERT RERANKER BENCHMARK RESULTS"
        echo "=========================================="
        printf "  %-20s %8.4f seconds\n" "$MODEL_NAME" "$duration"
        echo "=========================================="
        
        return 0
    else
        echo ""
        echo "=========================================="
        echo "COLBERT RERANKER BENCHMARK RESULTS"
        echo "=========================================="
        echo "  $MODEL_NAME: FAILED"
        echo "=========================================="
        
        return 1
    fi
}

# Main function
main() {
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
        benchmark_colbert_model "$query" "${documents[@]}"
    else
        test_colbert_model "$query" "${documents[@]}"
    fi
    
    return 0
}

# Script execution
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
