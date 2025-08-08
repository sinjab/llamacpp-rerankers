#!/bin/bash

# Simple test script for BGE reranker
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"

# Source utilities
source "$PROJECT_ROOT/utils/common.sh"
source "$PROJECT_ROOT/utils/server_utils.sh"
source "$PROJECT_ROOT/utils/json_parser.sh"

# Default values
MODEL_NAME="bge-v2-m3"
MODELS_PATH="${MODELS_PATH:-/Users/khs/Downloads/rerankers}"
PORT=8080
QUERY=""
DOCUMENTS=()
TEST_FILE=""
TOP_K=3

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL_NAME="$2"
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
        --debug)
            DEBUG=true
            shift
            ;;
        *)
            log_error "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Main reranking function
run_reranking() {
    local model="$1"
    local query="$2"
    shift 2
    local docs=("$@")
    
    log_info "Testing reranker: $(get_reranker_name "$model")"
    
    # Get model filename
    local model_file
    if ! model_file=$(get_model_filename "$model"); then
        log_error "Failed to get model filename for: $model"
        return 1
    fi
    
    local model_path="$MODELS_PATH/$model_file"
    
    # Validate model file exists
    if [[ ! -f "$model_path" ]]; then
        log_error "Model file not found: $model_path"
        return 1
    fi
    
    log_info "Using model file: $model_file"
    log_info "Query: $query"
    log_info "Documents (${#docs[@]}):"
    for i in "${!docs[@]}"; do
        log_info "  [$i] ${docs[i]}"
    done
    
    # Find available port
    local available_port
    if ! available_port=$(find_available_port $PORT); then
        log_error "No available ports found"
        return 1
    fi
    
    # Start server
    log_info "Starting server on port $available_port..."
    if ! start_llama_server "$model_path" "$available_port" 30; then
        log_error "Failed to start server"
        return 1
    fi
    
    # Setup cleanup
    trap "stop_llama_server $available_port" EXIT
    
    # Create rerank request
    local request_json
    request_json=$(create_rerank_request "$query" "reranker" "$TOP_K" "${docs[@]}")
    
    log_debug "Request JSON: $request_json"
    
    # Send request with retry logic for model loading
    local response
    local results
    local retry_count=0
    local max_retries=12  # 12 attempts with 5 second delays = 1 minute total
    
    while [[ $retry_count -lt $max_retries ]]; do
        if ! response=$(send_rerank_request "$available_port" "$request_json" 30); then
            log_error "Failed to send rerank request"
            return 1
        fi
        
        log_debug "Response: $response"
        
        # Try to parse results
        if results=$(parse_rerank_response "$response"); then
            # Success! Break out of retry loop
            break
        else
            # Check if it's a loading error (return code 2)
            local parse_exit_code=$?
            if [[ $parse_exit_code -eq 2 ]]; then
                # Model still loading, wait and retry
                retry_count=$((retry_count + 1))
                if [[ $retry_count -lt $max_retries ]]; then
                    log_info "Model still loading, waiting 5 seconds... (attempt $retry_count/$max_retries)"
                    sleep 5
                else
                    log_error "Model loading timeout after $max_retries attempts"
                    return 1
                fi
            else
                # Other error, fail immediately
                log_error "Failed to parse response"
                return 1
            fi
        fi
    done
    
    log_success "Reranking completed!"
    echo "Results:"
    
    # Format results with original documents
    echo "$results" | jq -r --argjson docs "$(printf '%s\n' "${docs[@]}" | jq -R . | jq -s .)" \
        '.[] | "[\(.index)] Score: \(.relevance_score | . * 1000 | floor / 1000) - " + $docs[.index]'
    
    return 0
}

# Main execution
main() {
    if [[ -n "$TEST_FILE" ]]; then
        if ! validate_json_file "$TEST_FILE"; then
            exit 1
        fi
        
        QUERY=$(parse_query_from_json "$TEST_FILE")
        # Parse documents into array
        local doc_index=0
        while IFS= read -r doc; do
            DOCUMENTS[$doc_index]="$doc"
            doc_index=$((doc_index + 1))
        done < <(parse_documents_from_json "$TEST_FILE")
    fi
    
    if [[ -z "$QUERY" ]]; then
        log_error "Query is required"
        exit 1
    fi
    
    if [[ ${#DOCUMENTS[@]} -eq 0 ]]; then
        log_error "At least one document is required"
        exit 1
    fi
    
    run_reranking "$MODEL_NAME" "$QUERY" "${DOCUMENTS[@]}"
}

main "$@"
