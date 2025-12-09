#!/bin/bash
# =============================================================================
# EKS Trainium & Inferentia2 Demo - Deployment Script
# =============================================================================
# This script automates the deployment of the entire demo infrastructure
# including Terraform resources and Kubernetes workloads.
# =============================================================================

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Default values
AWS_REGION="${AWS_REGION:-us-west-2}"
ENVIRONMENT="${ENVIRONMENT:-demo}"
SKIP_TERRAFORM="${SKIP_TERRAFORM:-false}"
SKIP_K8S="${SKIP_K8S:-false}"
DRY_RUN="${DRY_RUN:-false}"

# Functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Deploy the EKS Trainium & Inferentia2 demo infrastructure.

OPTIONS:
    -r, --region REGION       AWS region (default: us-west-2)
    -e, --environment ENV     Environment name (default: demo)
    --skip-terraform          Skip Terraform deployment
    --skip-k8s                Skip Kubernetes deployment
    --dry-run                 Show what would be done without making changes
    --destroy                 Destroy all resources
    -h, --help                Show this help message

EXAMPLES:
    $0                        # Deploy everything
    $0 --region us-east-1     # Deploy to us-east-1
    $0 --skip-terraform       # Only deploy Kubernetes resources
    $0 --destroy              # Tear down all resources

EOF
    exit 0
}

check_prerequisites() {
    log_info "Checking prerequisites..."
    
    local missing=()
    
    # Check required tools
    command -v aws >/dev/null 2>&1 || missing+=("aws-cli")
    command -v terraform >/dev/null 2>&1 || missing+=("terraform")
    command -v kubectl >/dev/null 2>&1 || missing+=("kubectl")
    command -v helm >/dev/null 2>&1 || missing+=("helm")
    
    if [ ${#missing[@]} -ne 0 ]; then
        log_error "Missing required tools: ${missing[*]}"
        log_info "Please install the missing tools and try again."
        exit 1
    fi
    
    # Check AWS credentials
    if ! aws sts get-caller-identity >/dev/null 2>&1; then
        log_error "AWS credentials not configured or invalid"
        log_info "Please configure AWS credentials using 'aws configure' or environment variables"
        exit 1
    fi
    
    # Check Terraform version
    TF_VERSION=$(terraform version -json | jq -r '.terraform_version' 2>/dev/null || echo "0.0.0")
    if ! [[ "$TF_VERSION" =~ ^1\.[5-9] ]] && ! [[ "$TF_VERSION" =~ ^[2-9]\. ]]; then
        log_warning "Terraform version $TF_VERSION may not be compatible. Recommended: >= 1.5.0"
    fi
    
    log_success "All prerequisites satisfied"
}

deploy_terraform() {
    log_info "Deploying Terraform infrastructure..."
    
    cd "$PROJECT_ROOT/terraform"
    
    # Initialize Terraform
    log_info "Initializing Terraform..."
    if [ "$DRY_RUN" = "true" ]; then
        echo "  [DRY RUN] terraform init"
    else
        terraform init -upgrade
    fi
    
    # Create terraform.tfvars if it doesn't exist
    if [ ! -f terraform.tfvars ]; then
        log_info "Creating terraform.tfvars..."
        cat > terraform.tfvars << EOF
aws_region  = "$AWS_REGION"
environment = "$ENVIRONMENT"
EOF
    fi
    
    # Plan
    log_info "Planning Terraform changes..."
    if [ "$DRY_RUN" = "true" ]; then
        echo "  [DRY RUN] terraform plan"
    else
        terraform plan -out=tfplan
    fi
    
    # Apply
    log_info "Applying Terraform changes..."
    if [ "$DRY_RUN" = "true" ]; then
        echo "  [DRY RUN] terraform apply"
    else
        terraform apply tfplan
    fi
    
    # Get outputs
    if [ "$DRY_RUN" != "true" ]; then
        CLUSTER_NAME=$(terraform output -raw cluster_name)
        export CLUSTER_NAME
        
        log_success "Terraform deployment complete!"
        log_info "Cluster name: $CLUSTER_NAME"
    fi
    
    cd "$PROJECT_ROOT"
}

configure_kubectl() {
    log_info "Configuring kubectl..."
    
    if [ "$DRY_RUN" = "true" ]; then
        echo "  [DRY RUN] aws eks update-kubeconfig"
        return
    fi
    
    # Get cluster name from Terraform output
    cd "$PROJECT_ROOT/terraform"
    CLUSTER_NAME=$(terraform output -raw cluster_name 2>/dev/null || echo "")
    cd "$PROJECT_ROOT"
    
    if [ -z "$CLUSTER_NAME" ]; then
        log_error "Could not get cluster name from Terraform outputs"
        exit 1
    fi
    
    aws eks update-kubeconfig --region "$AWS_REGION" --name "$CLUSTER_NAME"
    
    # Verify connection
    if kubectl cluster-info >/dev/null 2>&1; then
        log_success "kubectl configured successfully"
    else
        log_error "Failed to connect to the cluster"
        exit 1
    fi
}

deploy_kubernetes() {
    log_info "Deploying Kubernetes resources..."
    
    cd "$PROJECT_ROOT/kubernetes"
    
    # Deploy namespaces
    log_info "Creating namespaces..."
    if [ "$DRY_RUN" = "true" ]; then
        echo "  [DRY RUN] kubectl apply -f namespaces.yaml"
    else
        kubectl apply -f namespaces.yaml
    fi
    
    # Deploy Neuron device plugin
    log_info "Deploying Neuron device plugin..."
    if [ "$DRY_RUN" = "true" ]; then
        echo "  [DRY RUN] kubectl apply -f neuron-device-plugin.yaml"
    else
        kubectl apply -f neuron-device-plugin.yaml
    fi
    
    # Wait for device plugin to be ready
    if [ "$DRY_RUN" != "true" ]; then
        log_info "Waiting for Neuron device plugin to be ready..."
        kubectl rollout status daemonset/neuron-device-plugin -n kube-system --timeout=300s || true
    fi
    
    # Create HuggingFace token secret (if provided)
    if [ -n "${HUGGINGFACE_TOKEN:-}" ]; then
        log_info "Creating HuggingFace token secret..."
        if [ "$DRY_RUN" = "true" ]; then
            echo "  [DRY RUN] kubectl create secret"
        else
            kubectl create secret generic huggingface-token \
                --from-literal=token="$HUGGINGFACE_TOKEN" \
                -n ml-training \
                --dry-run=client -o yaml | kubectl apply -f -
            
            kubectl create secret generic huggingface-token \
                --from-literal=token="$HUGGINGFACE_TOKEN" \
                -n ml-inference \
                --dry-run=client -o yaml | kubectl apply -f -
        fi
    else
        log_warning "HUGGINGFACE_TOKEN not set. Some features may not work."
    fi
    
    # Update IRSA role ARNs in manifests
    if [ "$DRY_RUN" != "true" ]; then
        update_irsa_annotations
    fi
    
    # Deploy training resources
    log_info "Deploying training resources..."
    if [ "$DRY_RUN" = "true" ]; then
        echo "  [DRY RUN] kubectl apply -f training/"
    else
        kubectl apply -f training/
    fi
    
    # Deploy inference resources
    log_info "Deploying inference resources..."
    if [ "$DRY_RUN" = "true" ]; then
        echo "  [DRY RUN] kubectl apply -f inference/"
    else
        kubectl apply -f inference/
    fi
    
    cd "$PROJECT_ROOT"
    
    log_success "Kubernetes deployment complete!"
}

update_irsa_annotations() {
    log_info "Updating IRSA annotations..."
    
    cd "$PROJECT_ROOT/terraform"
    
    TRAINING_ROLE_ARN=$(terraform output -raw training_irsa_role_arn 2>/dev/null || echo "")
    INFERENCE_ROLE_ARN=$(terraform output -raw inference_irsa_role_arn 2>/dev/null || echo "")
    
    cd "$PROJECT_ROOT"
    
    if [ -n "$TRAINING_ROLE_ARN" ]; then
        kubectl annotate serviceaccount training-sa \
            -n ml-training \
            eks.amazonaws.com/role-arn="$TRAINING_ROLE_ARN" \
            --overwrite || true
    fi
    
    if [ -n "$INFERENCE_ROLE_ARN" ]; then
        kubectl annotate serviceaccount inference-sa \
            -n ml-inference \
            eks.amazonaws.com/role-arn="$INFERENCE_ROLE_ARN" \
            --overwrite || true
    fi
}

destroy_all() {
    log_warning "This will destroy ALL resources. Are you sure? (yes/no)"
    read -r confirmation
    
    if [ "$confirmation" != "yes" ]; then
        log_info "Aborted."
        exit 0
    fi
    
    log_info "Destroying Kubernetes resources..."
    cd "$PROJECT_ROOT/kubernetes"
    kubectl delete -f inference/ --ignore-not-found || true
    kubectl delete -f training/ --ignore-not-found || true
    kubectl delete -f neuron-device-plugin.yaml --ignore-not-found || true
    kubectl delete -f namespaces.yaml --ignore-not-found || true
    cd "$PROJECT_ROOT"
    
    log_info "Destroying Terraform resources..."
    cd "$PROJECT_ROOT/terraform"
    terraform destroy -auto-approve
    cd "$PROJECT_ROOT"
    
    log_success "All resources destroyed!"
}

print_summary() {
    if [ "$DRY_RUN" = "true" ]; then
        log_info "Dry run complete. No changes were made."
        return
    fi
    
    echo ""
    echo "============================================================"
    echo "  Deployment Complete!"
    echo "============================================================"
    echo ""
    
    # Get cluster info
    cd "$PROJECT_ROOT/terraform"
    CLUSTER_NAME=$(terraform output -raw cluster_name 2>/dev/null || echo "N/A")
    EFS_ID=$(terraform output -raw efs_file_system_id 2>/dev/null || echo "N/A")
    S3_BUCKET=$(terraform output -raw s3_bucket_name 2>/dev/null || echo "N/A")
    cd "$PROJECT_ROOT"
    
    echo "  Cluster: $CLUSTER_NAME"
    echo "  Region:  $AWS_REGION"
    echo "  EFS ID:  $EFS_ID"
    echo "  S3:      $S3_BUCKET"
    echo ""
    echo "  Next Steps:"
    echo "  1. Verify nodes: kubectl get nodes"
    echo "  2. Check Neuron devices: kubectl get nodes -o jsonpath='{.items[*].status.allocatable}'"
    echo "  3. Start training: kubectl apply -f kubernetes/training/training-job.yaml"
    echo "  4. Check inference: kubectl get pods -n ml-inference"
    echo ""
    echo "============================================================"
}

# Parse arguments
DESTROY=false

while [[ $# -gt 0 ]]; do
    case $1 in
        -r|--region)
            AWS_REGION="$2"
            shift 2
            ;;
        -e|--environment)
            ENVIRONMENT="$2"
            shift 2
            ;;
        --skip-terraform)
            SKIP_TERRAFORM=true
            shift
            ;;
        --skip-k8s)
            SKIP_K8S=true
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --destroy)
            DESTROY=true
            shift
            ;;
        -h|--help)
            usage
            ;;
        *)
            log_error "Unknown option: $1"
            usage
            ;;
    esac
done

# Main execution
main() {
    echo ""
    echo "============================================================"
    echo "  EKS Trainium & Inferentia2 Demo Deployment"
    echo "============================================================"
    echo ""
    
    if [ "$DESTROY" = "true" ]; then
        destroy_all
        exit 0
    fi
    
    check_prerequisites
    
    if [ "$SKIP_TERRAFORM" != "true" ]; then
        deploy_terraform
    fi
    
    if [ "$SKIP_K8S" != "true" ]; then
        configure_kubectl
        deploy_kubernetes
    fi
    
    print_summary
}

main

