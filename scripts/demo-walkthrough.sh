#!/bin/bash
# =============================================================================
# EKS Trainium & Inferentia2 Demo - Live Walkthrough Script
# =============================================================================
# This script guides you through the demo, step by step.
# Run each section during your presentation.
# =============================================================================

set -euo pipefail

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

# Pause function
pause() {
    echo ""
    echo -e "${YELLOW}Press Enter to continue...${NC}"
    read -r
}

# Section header
section() {
    clear
    echo ""
    echo -e "${CYAN}============================================================${NC}"
    echo -e "${CYAN}  $1${NC}"
    echo -e "${CYAN}============================================================${NC}"
    echo ""
}

# Command display
show_cmd() {
    echo -e "${GREEN}\$ $1${NC}"
}

# Run command with display
run_cmd() {
    show_cmd "$1"
    eval "$1"
}

# =============================================================================
# SECTION 1: Introduction
# =============================================================================
demo_intro() {
    section "EKS Trainium & Inferentia2 Demo"
    
    echo -e "${BOLD}Welcome to the demo!${NC}"
    echo ""
    echo "This walkthrough covers:"
    echo "  1. Infrastructure Overview (Terraform)"
    echo "  2. Kubernetes Resources"
    echo "  3. Neuron Device Discovery"
    echo "  4. Training Job Submission"
    echo "  5. Inference Deployment"
    echo "  6. Live Inference Testing"
    echo ""
    echo -e "${YELLOW}Prerequisites:${NC}"
    echo "  - EKS cluster deployed with Trainium and Inferentia2 nodes"
    echo "  - kubectl configured"
    echo "  - Neuron device plugin installed"
    echo ""
    
    pause
}

# =============================================================================
# SECTION 2: Infrastructure Overview
# =============================================================================
demo_infrastructure() {
    section "1. Infrastructure Overview"
    
    echo -e "${BOLD}Let's look at the Terraform infrastructure:${NC}"
    echo ""
    
    echo "Project structure:"
    run_cmd "ls -la terraform/"
    
    pause
    
    echo ""
    echo -e "${BOLD}Key Terraform files:${NC}"
    echo "  - vpc.tf        : VPC with public/private subnets"
    echo "  - eks.tf        : EKS cluster configuration"
    echo "  - node-groups.tf: Trainium, Inferentia2, and system node groups"
    echo "  - storage.tf    : EFS for model checkpoints"
    echo "  - iam.tf        : IAM roles and IRSA configuration"
    echo ""
    
    echo -e "${BOLD}Node group configuration:${NC}"
    echo ""
    run_cmd "grep -A5 'trainium_instance_type' terraform/variables.tf || true"
    
    pause
}

# =============================================================================
# SECTION 3: Cluster Status
# =============================================================================
demo_cluster_status() {
    section "2. Cluster Status"
    
    echo -e "${BOLD}Checking cluster nodes:${NC}"
    echo ""
    run_cmd "kubectl get nodes -o wide"
    
    pause
    
    echo ""
    echo -e "${BOLD}Node labels showing Neuron capabilities:${NC}"
    echo ""
    run_cmd "kubectl get nodes -L node-type,aws.amazon.com/neuron"
    
    pause
    
    echo ""
    echo -e "${BOLD}Checking Neuron device resources:${NC}"
    echo ""
    run_cmd "kubectl get nodes -o jsonpath='{range .items[*]}{.metadata.name}{\"\\t\"}{.status.allocatable.aws\\.amazon\\.com/neuron}{\"\\n\"}{end}'"
    
    pause
}

# =============================================================================
# SECTION 4: Neuron Device Plugin
# =============================================================================
demo_neuron_plugin() {
    section "3. Neuron Device Plugin"
    
    echo -e "${BOLD}Checking Neuron device plugin status:${NC}"
    echo ""
    run_cmd "kubectl get daemonset neuron-device-plugin -n kube-system"
    
    pause
    
    echo ""
    echo -e "${BOLD}Device plugin pods:${NC}"
    echo ""
    run_cmd "kubectl get pods -n kube-system -l app.kubernetes.io/name=neuron-device-plugin -o wide"
    
    pause
    
    echo ""
    echo -e "${BOLD}Checking Neuron device discovery on a node:${NC}"
    echo ""
    
    # Get a neuron pod
    POD=$(kubectl get pods -n kube-system -l app.kubernetes.io/name=neuron-device-plugin -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || echo "")
    
    if [ -n "$POD" ]; then
        run_cmd "kubectl exec -n kube-system $POD -- neuron-ls 2>/dev/null || echo 'Unable to run neuron-ls'"
    else
        echo "No Neuron device plugin pods found."
    fi
    
    pause
}

# =============================================================================
# SECTION 5: Training Job
# =============================================================================
demo_training() {
    section "4. Training on Trainium"
    
    echo -e "${BOLD}Looking at the training job configuration:${NC}"
    echo ""
    run_cmd "cat kubernetes/training/training-job.yaml | head -50"
    
    pause
    
    echo ""
    echo -e "${BOLD}Key training optimizations:${NC}"
    echo "  - Distributed training with torchrun"
    echo "  - Tensor parallelism across 16 NeuronCores"
    echo "  - Gradient checkpointing for memory efficiency"
    echo "  - BF16 mixed precision training"
    echo ""
    
    echo -e "${BOLD}Submit training job:${NC}"
    echo ""
    show_cmd "kubectl apply -f kubernetes/training/training-job.yaml"
    echo ""
    echo -e "${YELLOW}[In a real demo, you would submit the job and show logs]${NC}"
    
    pause
    
    echo ""
    echo -e "${BOLD}Monitoring training:${NC}"
    echo ""
    run_cmd "kubectl get jobs -n ml-training"
    run_cmd "kubectl get pods -n ml-training"
    
    pause
}

# =============================================================================
# SECTION 6: Inference Deployment
# =============================================================================
demo_inference_deploy() {
    section "5. Inference on Inferentia2"
    
    echo -e "${BOLD}Inference deployment configuration:${NC}"
    echo ""
    run_cmd "cat kubernetes/inference/deployment.yaml | head -60"
    
    pause
    
    echo ""
    echo -e "${BOLD}Key inference optimizations:${NC}"
    echo "  - Model compiled for Inferentia2 using optimum-neuron"
    echo "  - BF16 precision for optimal performance"
    echo "  - Continuous batching for throughput"
    echo "  - KV-cache optimization"
    echo ""
    
    echo -e "${BOLD}Checking inference deployment:${NC}"
    echo ""
    run_cmd "kubectl get deployment -n ml-inference"
    run_cmd "kubectl get pods -n ml-inference"
    
    pause
    
    echo ""
    echo -e "${BOLD}Inference service:${NC}"
    echo ""
    run_cmd "kubectl get svc -n ml-inference"
    
    pause
}

# =============================================================================
# SECTION 7: Live Inference
# =============================================================================
demo_inference_test() {
    section "6. Live Inference Testing"
    
    echo -e "${BOLD}Getting inference endpoint:${NC}"
    echo ""
    
    # Try to get the LoadBalancer endpoint
    ENDPOINT=$(kubectl get svc mistral-inference-external -n ml-inference -o jsonpath='{.status.loadBalancer.ingress[0].hostname}' 2>/dev/null || echo "")
    
    if [ -z "$ENDPOINT" ]; then
        echo "LoadBalancer not ready. Using port-forward..."
        echo ""
        show_cmd "kubectl port-forward svc/mistral-inference -n ml-inference 8000:80 &"
        ENDPOINT="http://localhost:8000"
    else
        ENDPOINT="http://$ENDPOINT"
    fi
    
    echo "Endpoint: $ENDPOINT"
    
    pause
    
    echo ""
    echo -e "${BOLD}Health check:${NC}"
    echo ""
    show_cmd "curl -s $ENDPOINT/health | jq ."
    curl -s "$ENDPOINT/health" 2>/dev/null | jq . || echo "Service not available"
    
    pause
    
    echo ""
    echo -e "${BOLD}Test generation:${NC}"
    echo ""
    
    PROMPT="Explain AWS Inferentia2 in one sentence."
    echo "Prompt: $PROMPT"
    echo ""
    
    show_cmd "curl -s -X POST $ENDPOINT/v1/generate -H 'Content-Type: application/json' -d '{\"prompt\": \"$PROMPT\", \"max_tokens\": 100}'"
    
    curl -s -X POST "$ENDPOINT/v1/generate" \
        -H "Content-Type: application/json" \
        -d "{\"prompt\": \"$PROMPT\", \"max_tokens\": 100}" 2>/dev/null | jq . || echo "Service not available"
    
    pause
    
    echo ""
    echo -e "${BOLD}Running performance test:${NC}"
    echo ""
    show_cmd "python3 scripts/demo-inference.py --endpoint $ENDPOINT --num-prompts 3"
    
    pause
}

# =============================================================================
# SECTION 8: Monitoring
# =============================================================================
demo_monitoring() {
    section "7. Monitoring & Observability"
    
    echo -e "${BOLD}Pod resource usage:${NC}"
    echo ""
    run_cmd "kubectl top pods -n ml-inference 2>/dev/null || echo 'Metrics server not available'"
    
    pause
    
    echo ""
    echo -e "${BOLD}Inference metrics (Prometheus format):${NC}"
    echo ""
    
    ENDPOINT=$(kubectl get svc mistral-inference-external -n ml-inference -o jsonpath='{.status.loadBalancer.ingress[0].hostname}' 2>/dev/null || echo "localhost:8000")
    
    show_cmd "curl -s http://$ENDPOINT/metrics | head -20"
    curl -s "http://$ENDPOINT/metrics" 2>/dev/null | head -20 || echo "Metrics not available"
    
    pause
    
    echo ""
    echo -e "${BOLD}HPA status:${NC}"
    echo ""
    run_cmd "kubectl get hpa -n ml-inference"
    
    pause
}

# =============================================================================
# SECTION 9: Cost & Performance Summary
# =============================================================================
demo_summary() {
    section "8. Summary & Key Takeaways"
    
    echo -e "${BOLD}Cost Comparison (approximate):${NC}"
    echo ""
    echo "  Instance Type      | Hourly Cost | Performance"
    echo "  -------------------|-------------|------------------"
    echo "  trn1.32xlarge      | \$21.50     | Training: 16 NeuronCores"
    echo "  inf2.xlarge        | \$0.76      | Inference: 2 NeuronCores"
    echo "  p4d.24xlarge (A100)| \$32.77     | 8x A100 GPUs"
    echo ""
    echo -e "${GREEN}  Potential savings: 40-60% vs GPU instances${NC}"
    echo ""
    
    pause
    
    echo -e "${BOLD}Key Takeaways:${NC}"
    echo ""
    echo "  1. Trainium excels at distributed training workloads"
    echo "  2. Inferentia2 provides cost-effective inference"
    echo "  3. Neuron SDK integrates with PyTorch and HuggingFace"
    echo "  4. EKS provides production-grade orchestration"
    echo "  5. IaC (Terraform) enables reproducible deployments"
    echo ""
    
    pause
    
    echo -e "${BOLD}Resources:${NC}"
    echo ""
    echo "  - AWS Neuron SDK: https://awsdocs-neuron.readthedocs-hosted.com/"
    echo "  - Optimum Neuron: https://huggingface.co/docs/optimum-neuron/"
    echo "  - This demo repo: [your-repo-url]"
    echo ""
    
    echo -e "${CYAN}============================================================${NC}"
    echo -e "${CYAN}  Thank you for attending! Questions?${NC}"
    echo -e "${CYAN}============================================================${NC}"
    echo ""
}

# =============================================================================
# Main Menu
# =============================================================================
main_menu() {
    while true; do
        clear
        echo ""
        echo -e "${CYAN}============================================================${NC}"
        echo -e "${CYAN}  EKS Trainium & Inferentia2 Demo - Menu${NC}"
        echo -e "${CYAN}============================================================${NC}"
        echo ""
        echo "  1. Introduction"
        echo "  2. Infrastructure Overview"
        echo "  3. Cluster Status"
        echo "  4. Neuron Device Plugin"
        echo "  5. Training on Trainium"
        echo "  6. Inference on Inferentia2"
        echo "  7. Live Inference Testing"
        echo "  8. Monitoring"
        echo "  9. Summary"
        echo ""
        echo "  a. Run All Sections"
        echo "  q. Quit"
        echo ""
        echo -n "Select an option: "
        read -r choice
        
        case $choice in
            1) demo_intro ;;
            2) demo_infrastructure ;;
            3) demo_cluster_status ;;
            4) demo_neuron_plugin ;;
            5) demo_training ;;
            6) demo_inference_deploy ;;
            7) demo_inference_test ;;
            8) demo_monitoring ;;
            9) demo_summary ;;
            a|A)
                demo_intro
                demo_infrastructure
                demo_cluster_status
                demo_neuron_plugin
                demo_training
                demo_inference_deploy
                demo_inference_test
                demo_monitoring
                demo_summary
                ;;
            q|Q) exit 0 ;;
            *) echo "Invalid option" ;;
        esac
    done
}

# Run
main_menu

