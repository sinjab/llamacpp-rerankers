#!/bin/bash

# Main CLI interface for llamacpp-rerankers
# Unified interface for all reranker models

set -eo pipefail

# Source common utilities
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/utils/common.sh"
source "$SCRIPT_DIR/utils/json_parser.sh"
source "$SCRIPT_DIR/utils/server_utils.sh"

# Default values
MODELS_PATH="${MODELS_PATH:-/Users/khs/Downloads/rerankers}"
RERANKER=""
QUERY=""
DOCUMENTS=()
TEST_FILE=""
TOP_K=3
BENCHMARK=false
SERVER_MODE=false
PORT=8080
TIMEOUT=30
DEBUG=false

# Get script path for reranker
get_reranker_script() {
    local reranker="$1"
    case "$reranker" in
        "bge-base"|"bge-large"|"bge-v2-m3"|"bge-v2-gemma")
            echo "scripts/bge_reranker.sh"
            ;;
        "qwen-0.6b"|"qwen-4b"|"qwen-8b")
            echo "scripts/qwen_reranker.sh"
            ;;
        "jina-tiny"|"jina-v2"|"jina-m0")
            echo "scripts/jina_reranker.sh"
            ;;
        "mxbai")
            echo "scripts/mxbai_reranker.sh"
            ;;
        "msmarco-l4"|"msmarco-l12")
            echo "scripts/msmarco_reranker.sh"
            ;;
        "colbert")
            echo "scripts/colbert_reranker.sh"
            ;;
        *)
            return 1
            ;;
    esac
}

# Validate reranker name
is_valid_reranker() {
    local reranker="$1"
    case "$reranker" in
        "bge-base"|"bge-large"|"bge-v2-m3"|"bge-v2-gemma"|"qwen-0.6b"|"qwen-4b"|"qwen-8b"|"jina-tiny"|"jina-v2"|"jina-m0"|"mxbai"|"msmarco-l4"|"msmarco-l12"|"colbert")
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

# Show usage information
show_usage() {
    cat << EOF
llamacpp-rerankers - Unified CLI for reranker models

USAGE:
    $0 [OPTIONS]

OPTIONS:
    --reranker MODEL        Specify reranker model (required)
    --query TEXT           Query text to rerank against
    --documents DOC...     Documents to rerank (space-separated)
    --test-file FILE       JSON file with query and documents
    --top-k N             Number of top results to return (default: 3)
    --benchmark           Run benchmark mode with timing
    --server              Start in server mode
    --port PORT           Server port (default: 8080)
    --timeout SECONDS     Server timeout (default: 30)
    --models-path PATH    Path to GGUF models directory
    --debug               Enable debug output
    --help                Show this help

AVAILABLE RERANKERS:
    BGE Models:
        bge-base           BGE Base reranker
        bge-large          BGE Large reranker  
        bge-v2-m3          BGE V2-M3 multilingual
        bge-v2-gemma       BGE V2-Gemma LLM-based

    Qwen Models:
        qwen-0.6b          Qwen 0.6B reranker
        qwen-4b            Qwen 4B reranker
        qwen-8b            Qwen 8B reranker

    Jina Models:
        jina-tiny          Jina v1 Tiny English
        jina-v2            Jina v2 Base Multilingual
        jina-m0            Jina M0 model

    Other Models:
        mxbai              MixedBread AI Large v2
        msmarco-l4         MS MARCO MiniLM L4
        msmarco-l12        MS MARCO MiniLM L12
        colbert            ColBERT v2.0

EXAMPLES:
    # Basic usage with query and documents
    $0 --reranker bge-v2-m3 --query "AI research" --documents "Machine learning paper" "Weather report"
    
    # Using test file
    $0 --reranker qwen-4b --test-file test_data/test_ml.json
    
    # Benchmark mode
    $0 --reranker mxbai --benchmark --test-file test_data/test_simple.json
    
    # Server mode
    $0 --reranker bge-large --server --port 8080
    
    # Compare all models
    $0 --benchmark --test-file test_data/test_ml.json --reranker all

EOF
}

# Parse command line arguments
parse_arguments() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            --reranker)
                RERANKER="$2"
                shift 2
                ;;
            --query)
                QUERY="$2"
                shift 2
                ;;
            --documents)
                shift
                while [[ $# -gt 0 ]] && [[ ! "$1" =~ ^-- ]]; do
                    DOCUMENTS+=("$1")
                    shift
                done
                ;;
            --test-file)
                TEST_FILE="$2"
                shift 2
                ;;
            --top-k)
                TOP_K="$2"
                shift 2
                ;;
            --benchmark)
                BENCHMARK=true
                shift
                ;;
            --server)
                SERVER_MODE=true
                shift
                ;;
            --port)
                PORT="$2"
                shift 2
                ;;
            --timeout)
                TIMEOUT="$2"
                shift 2
                ;;
            --models-path)
                MODELS_PATH="$2"
                shift 2
                ;;
            --debug)
                DEBUG=true
                shift
                ;;
            --help)
                show_usage
                exit 0
                ;;
            *)
                log_error "Unknown option: $1"
                show_usage
                exit 1
                ;;
        esac
    done
}

# Export variables for subprocesses
export_variables() {
    export RERANKER="$RERANKER"
    export QUERY="$QUERY"
    export TEST_FILE="$TEST_FILE"
    export TOP_K="$TOP_K"
    export BENCHMARK="$BENCHMARK"
    export SERVER_MODE="$SERVER_MODE"
    # Only export PORT to subprocesses when explicitly running in server mode.
    # Otherwise, leave it unset so child scripts can choose an available port.
    if [[ "$SERVER_MODE" == "true" ]]; then
        export PORT="$PORT"
    else
        unset PORT
    fi
    export TIMEOUT="$TIMEOUT"
    export MODELS_PATH
    export DEBUG
}

# Validate arguments
validate_arguments() {
    # Check if we have either test file or query+documents
    if [[ -z "$TEST_FILE" ]] && [[ -z "$QUERY" ]]; then
        log_error "Either --test-file or --query must be provided"
        return 1
    fi
    
    if [[ -n "$TEST_FILE" ]] && [[ -n "$QUERY" ]]; then
        log_error "Cannot specify both --test-file and --query"
        return 1
    fi
    
    # Validate test file if provided
    if [[ -n "$TEST_FILE" ]]; then
        if ! validate_json_file "$TEST_FILE"; then
            return 1
        fi
    fi
    
    # Validate query and documents if provided
    if [[ -n "$QUERY" ]] && [[ ${#DOCUMENTS[@]} -eq 0 ]]; then
        log_error "Documents must be provided with --query"
        return 1
    fi
    
    # Validate reranker (unless benchmarking all)
    if [[ "$RERANKER" != "all" ]] && [[ -z "$RERANKER" ]]; then
        log_error "Reranker must be specified with --reranker"
        return 1
    fi
    
    # Validate models path
    if [[ ! -d "$MODELS_PATH" ]]; then
        log_error "Models path does not exist: $MODELS_PATH"
        return 1
    fi
    
    return 0
}

# Run specific reranker
run_reranker() {
    local reranker="$1"
    local script
    if ! script=$(get_reranker_script "$reranker"); then
        log_error "Unknown reranker: $reranker"
        return 1
    fi
    
    if [[ ! -f "$script" ]]; then
        log_error "Reranker script not found: $script"
        return 1
    fi
    
    log_info "Running reranker: $reranker"
    
    # Build arguments for the script
    local args=()
    
    if [[ -n "$TEST_FILE" ]]; then
        args+=("--test-file" "$TEST_FILE")
    fi
    
    if [[ -n "$QUERY" ]]; then
        args+=("--query" "$QUERY")
        for doc in "${DOCUMENTS[@]}"; do
            args+=("--documents" "$doc")
        done
    fi
    
    args+=("--model" "$reranker")
    args+=("--top-k" "$TOP_K")
    
    if [[ "$BENCHMARK" == "true" ]]; then
        args+=("--benchmark")
    fi
    
    if [[ "$SERVER_MODE" == "true" ]]; then
        args+=("--server")
        args+=("--port" "$PORT")
    fi
    
    if [[ "$DEBUG" == "true" ]]; then
        args+=("--debug")
    fi
    
    # Execute the reranker script
    if ! "$script" "${args[@]}"; then
        log_error "Failed to run reranker: $reranker"
        return 1
    fi
    
    return 0
}

# Run benchmark across all models
run_benchmark_all() {
    log_info "Running benchmark across all rerankers..."
    
    local results_file="/tmp/reranker_benchmark_$(date +%s).json"
    echo "{\"benchmark_results\": []}" > "$results_file"
    
    local all_rerankers="bge-base bge-large bge-v2-m3 bge-v2-gemma qwen-0.6b qwen-4b qwen-8b jina-tiny jina-v2 jina-m0 mxbai msmarco-l4 msmarco-l12 colbert"
    local total_models=14
    local current=0
    
    for reranker in $all_rerankers; do
        current=$((current + 1))
        log_info "[$current/$total_models] Testing $reranker..."
        
        # Temporarily set reranker for this run
        local original_reranker="$RERANKER"
        RERANKER="$reranker"
        export RERANKER
        
        local start_time=$(date +%s.%N)
        
        if run_reranker "$reranker"; then
            local end_time=$(date +%s.%N)
            local duration=$(echo "$end_time - $start_time" | bc)
            log_success "$reranker completed in ${duration}s"
        else
            log_error "$reranker failed"
        fi
        
        # Restore original reranker
        RERANKER="$original_reranker"
        export RERANKER
    done
    
    log_success "Benchmark completed. Results saved to: $results_file"
}

# Main execution function
main() {
    # Parse arguments
    parse_arguments "$@"
    
    # Export variables for child processes
    export_variables
    
    # Validate arguments
    if ! validate_arguments; then
        exit 1
    fi
    
    # Check dependencies
    if ! check_dependencies; then
        log_error "Missing dependencies. Run ./install.sh to install them."
        exit 1
    fi
    
    # Run benchmark on all models if requested
    if [[ "$RERANKER" == "all" ]]; then
        run_benchmark_all
        exit $?
    fi
    
    # Run specific reranker
    if ! run_reranker "$RERANKER"; then
        exit 1
    fi
    
    log_success "Completed successfully"
}

# Check if script is being sourced or executed
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
