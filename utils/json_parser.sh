#!/bin/bash

# JSON parsing utilities for llamacpp-rerankers

# Validate JSON file format
validate_json_file() {
    local file="$1"
    
    if [[ ! -f "$file" ]]; then
        log_error "Test file not found: $file"
        return 1
    fi
    
    # Check if file is valid JSON
    if ! jq empty "$file" >/dev/null 2>&1; then
        log_error "Invalid JSON format in file: $file"
        return 1
    fi
    
    # Check required fields
    if ! jq -e '.query' "$file" >/dev/null 2>&1; then
        log_error "Missing 'query' field in JSON file: $file"
        return 1
    fi
    
    if ! jq -e '.documents' "$file" >/dev/null 2>&1; then
        log_error "Missing 'documents' field in JSON file: $file"
        return 1
    fi
    
    # Check that documents is an array
    if ! jq -e '.documents | type == "array"' "$file" >/dev/null 2>&1; then
        log_error "'documents' field must be an array in JSON file: $file"
        return 1
    fi
    
    # Check that documents array is not empty
    local doc_count
    doc_count=$(jq -r '.documents | length' "$file")
    if [[ "$doc_count" -eq 0 ]]; then
        log_error "'documents' array cannot be empty in JSON file: $file"
        return 1
    fi
    
    log_debug "JSON file validation passed: $file"
    return 0
}

# Parse query from JSON file
parse_query_from_json() {
    local file="$1"
    
    if ! validate_json_file "$file"; then
        return 1
    fi
    
    jq -r '.query' "$file"
}

# Parse documents from JSON file
parse_documents_from_json() {
    local file="$1"
    
    if ! validate_json_file "$file"; then
        return 1
    fi
    
    jq -r '.documents[]' "$file"
}

# Parse instruction from JSON file (optional)
parse_instruction_from_json() {
    local file="$1"
    
    if ! validate_json_file "$file"; then
        return 1
    fi
    
    # Return instruction if exists, otherwise empty string
    jq -r '.instruction // ""' "$file"
}

# Create rerank request JSON
create_rerank_request() {
    local query="$1"
    local model="$2"
    local top_k="$3"
    shift 3
    local documents=("$@")
    
    # Start building JSON
    local json_docs=""
    for doc in "${documents[@]}"; do
        if [[ -n "$json_docs" ]]; then
            json_docs+=","
        fi
        # Escape quotes and newlines in document text
        local escaped_doc
        escaped_doc=$(echo "$doc" | jq -R .)
        json_docs+="$escaped_doc"
    done
    
    # Create complete JSON request
    cat <<EOF
{
  "model": "$model",
  "query": $(echo "$query" | jq -R .),
  "documents": [$json_docs],
  "top_n": $top_k
}
EOF
}

# Parse rerank response
parse_rerank_response() {
    local response="$1"
    
    # Check if response is valid JSON
    if ! echo "$response" | jq empty >/dev/null 2>&1; then
        log_error "Invalid JSON response from server"
        return 1
    fi
    
    # Check for error in response
    if echo "$response" | jq -e '.error' >/dev/null 2>&1; then
        local error_msg
        error_msg=$(echo "$response" | jq -r '.error.message // .error // "Unknown error"')
        local error_code
        error_code=$(echo "$response" | jq -r '.error.code // "unknown"')
        
        if [[ "$error_code" == "503" ]]; then
            log_warning "Server still loading model, please wait..."
            return 2  # Special return code for loading
        else
            log_error "Server error ($error_code): $error_msg"
            return 1
        fi
    fi
    
    # Extract results
    if ! echo "$response" | jq -e '.results' >/dev/null 2>&1; then
        log_error "No results found in server response"
        return 1
    fi
    
    echo "$response" | jq '.results'
}

# Format rerank results for display
format_rerank_results() {
    local results="$1"
    local show_scores="${2:-true}"
    
    if [[ "$show_scores" == "true" ]]; then
        echo "$results" | jq -r '.[] | "[\(.index)] Score: \(.relevance_score | . * 1000 | floor / 1000) - \(.document.text)"'
    else
        echo "$results" | jq -r '.[] | "[\(.index)] \(.document.text)"'
    fi
}

# Extract timing information from response
extract_timing() {
    local response="$1"
    
    # Try to extract timing information if available
    if echo "$response" | jq -e '.usage.total_time' >/dev/null 2>&1; then
        echo "$response" | jq -r '.usage.total_time'
    elif echo "$response" | jq -e '.timing.total_time' >/dev/null 2>&1; then
        echo "$response" | jq -r '.timing.total_time'
    else
        echo "0"
    fi
}

# Create benchmark summary JSON
create_benchmark_summary() {
    local model="$1"
    local query="$2"
    local doc_count="$3"
    local total_time="$4"
    local success="$5"
    
    cat <<EOF
{
  "model": "$model",
  "query": "$query",
  "document_count": $doc_count,
  "total_time": $total_time,
  "success": $success,
  "timestamp": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
}
