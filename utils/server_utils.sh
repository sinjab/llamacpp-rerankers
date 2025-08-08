#!/bin/bash

# Server utilities for llamacpp-rerankers

# Start llama-server with reranking support
start_llama_server() {
    local model_path="$1"
    local port="$2"
    local timeout="${3:-30}"
    
    if [[ ! -f "$model_path" ]]; then
        log_error "Model file not found: $model_path"
        return 1
    fi
    
    if ! is_port_available "$port"; then
        log_error "Port $port is already in use"
        return 1
    fi
    
    log_info "Starting llama-server on port $port..."
    log_debug "Model: $model_path"
    
    # Start server in background
    # Allow configurable pooling via LLAMA_POOLING env var. If empty, omit the flag.
    # Default to "rank" for models that support RANK pooling (e.g., BGE/Jina/MS MARCO).
    local pooling_value
    pooling_value="${LLAMA_POOLING:-rank}"

    llama-server \
        --model "$model_path" \
        --port "$port" \
        --reranking \
        --embedding \
        ${pooling_value:+--pooling "$pooling_value"} \
        --ctx-size 512 \
        --batch-size 32 \
        --threads 4 \
        --verbose \
        >/tmp/llama-server-$port.log 2>&1 &
    
    local server_pid=$!
    echo "$server_pid" > "/tmp/llama-server-$port.pid"
    
    log_debug "Server PID: $server_pid"
    
    # Wait for server to be ready
    if ! wait_for_server "$port" "$timeout"; then
        stop_llama_server "$port"
        return 1
    fi
    
    return 0
}

# Stop llama-server
stop_llama_server() {
    local port="$1"
    local pid_file="/tmp/llama-server-$port.pid"
    
    if [[ -f "$pid_file" ]]; then
        local pid
        pid=$(cat "$pid_file")
        
        if kill -0 "$pid" 2>/dev/null; then
            log_info "Stopping llama-server (PID: $pid) on port $port..."
            kill "$pid"
            
            # Wait for process to terminate
            local timeout=10
            local count=0
            while kill -0 "$pid" 2>/dev/null && [[ $count -lt $timeout ]]; do
                sleep 1
                count=$((count + 1))
            done
            
            # Force kill if still running
            if kill -0 "$pid" 2>/dev/null; then
                log_warning "Force killing server (PID: $pid)"
                kill -9 "$pid"
            fi
        fi
        
        rm -f "$pid_file"
    fi
    
    # Clean up log file
    rm -f "/tmp/llama-server-$port.log"
    
    log_success "Server on port $port stopped"
}

# Check if server is running
is_server_running() {
    local port="$1"
    curl -s "http://localhost:$port/health" >/dev/null 2>&1
}

# Send rerank request to server
send_rerank_request() {
    local port="$1"
    local request_json="$2"
    local timeout="${3:-30}"
    
    if ! is_server_running "$port"; then
        log_error "Server is not running on port $port"
        return 1
    fi
    
    log_debug "Sending rerank request to localhost:$port/v1/rerank"
    log_debug "Request: $request_json"
    
    local response
    response=$(curl -s \
        --max-time "$timeout" \
        -H "Content-Type: application/json" \
        -d "$request_json" \
        "http://localhost:$port/v1/rerank")
    
    local curl_exit_code=$?
    
    if [[ $curl_exit_code -ne 0 ]]; then
        log_error "Failed to send request to server (curl exit code: $curl_exit_code)"
        return 1
    fi
    
    if [[ -z "$response" ]]; then
        log_error "Empty response from server"
        return 1
    fi
    
    log_debug "Response: $response"
    echo "$response"
    return 0
}

# Get server health status
get_server_health() {
    local port="$1"
    
    if ! curl -s "http://localhost:$port/health" 2>/dev/null; then
        return 1
    fi
    
    return 0
}

# Get server metrics
get_server_metrics() {
    local port="$1"
    
    curl -s "http://localhost:$port/metrics" 2>/dev/null || echo "{}"
}

# Clean up all running servers
cleanup_all_servers() {
    log_info "Cleaning up all running llama-servers..."
    
    # Find all PID files
    for pid_file in /tmp/llama-server-*.pid; do
        if [[ -f "$pid_file" ]]; then
            local port
            port=$(basename "$pid_file" .pid | sed 's/llama-server-//')
            stop_llama_server "$port"
        fi
    done
    
    # Also kill any remaining llama-server processes
    if command -v pgrep >/dev/null 2>&1; then
        local pids
        pids=$(pgrep -f "llama-server.*--reranking" || true)
        if [[ -n "$pids" ]]; then
            log_info "Killing remaining llama-server processes: $pids"
            echo "$pids" | xargs kill -TERM 2>/dev/null || true
            sleep 2
            echo "$pids" | xargs kill -KILL 2>/dev/null || true
        fi
    fi
    
    log_success "Server cleanup completed"
}

# Setup signal handlers for cleanup
setup_cleanup_handlers() {
    trap cleanup_all_servers EXIT
    trap cleanup_all_servers INT
    trap cleanup_all_servers TERM
}

# Find available port
find_available_port() {
    local start_port="${1:-8080}"
    local max_port="${2:-8999}"
    
    for ((port=start_port; port<=max_port; port++)); do
        if is_port_available "$port"; then
            echo "$port"
            return 0
        fi
    done
    
    log_error "No available ports found in range $start_port-$max_port"
    return 1
}

# Rerank documents using server
rerank_with_server() {
    local port="$1"
    local query="$2" 
    local top_k="$3"
    shift 3
    local documents=("$@")
    
    # Create rerank request
    local request_json
    request_json=$(create_rerank_request "$query" "reranker" "$top_k" "${documents[@]}")
    
    log_debug "Request JSON: $request_json"
    
    # Send request with retry logic for model loading
    local response
    local results
    local retry_count=0
    local max_retries=12  # 12 attempts with 5 second delays = 1 minute total
    
    while [[ $retry_count -lt $max_retries ]]; do
        if ! response=$(send_rerank_request "$port" "$request_json" 30); then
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
    
    # Display results
    log_success "Reranking completed!"
    echo "Results:"
    echo "$results"
    
    return 0
}
