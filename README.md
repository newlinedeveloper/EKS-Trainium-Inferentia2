# Scaling Custom LLMs on EKS: Trainium and Inferentia2-Powered AI Infrastructure

A complete, production-ready demo for training and deploying Large Language Models (LLMs) on Amazon EKS using AWS Trainium for training and AWS Inferentia2 for inference.

## Overview

This repository demonstrates how to build a unified, cost-efficient LLM platform using:
- **AWS Trainium** (`trn1.32xlarge`) for distributed model training
- **AWS Inferentia2** (`inf2.xlarge`) for high-performance inference
- **Amazon EKS** for container orchestration
- **Terraform** for infrastructure as code

### Key Features

- End-to-end IaC with Terraform
- Distributed training with tensor parallelism on Trainium
- Optimized inference serving on Inferentia2
- Kubernetes-native deployment patterns
- Comprehensive monitoring and observability
- Cost-effective alternative to GPU instances

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Amazon EKS Cluster                          │
├─────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────┐  │
│  │  System Nodes   │  │ Trainium Nodes  │  │ Inferentia2 Nodes   │  │
│  │   (m5.large)    │  │ (trn1.32xlarge) │  │   (inf2.xlarge)     │  │
│  │                 │  │                 │  │                     │  │
│  │ - CoreDNS       │  │ - Training Jobs │  │ - Inference Pods    │  │
│  │ - Metrics       │  │ - 16 NeuronCores│  │ - 2 NeuronCores     │  │
│  │ - Monitoring    │  │ - EFA enabled   │  │ - Auto-scaling      │  │
│  └─────────────────┘  └─────────────────┘  └─────────────────────┘  │
├─────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │                    Neuron Device Plugin                      │    │
│  │            (discovers and exposes Neuron devices)            │    │
│  └─────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        │                           │                           │
        ▼                           ▼                           ▼
┌───────────────┐          ┌───────────────┐          ┌───────────────┐
│  Amazon EFS   │          │   Amazon S3   │          │  CloudWatch   │
│ (Checkpoints) │          │   (Models)    │          │  (Metrics)    │
└───────────────┘          └───────────────┘          └───────────────┘
```

## Prerequisites

### Required Tools

- [AWS CLI](https://aws.amazon.com/cli/) v2.x
- [Terraform](https://www.terraform.io/) >= 1.5.0
- [kubectl](https://kubernetes.io/docs/tasks/tools/) >= 1.28
- [Helm](https://helm.sh/) >= 3.12
- Python >= 3.10

### AWS Requirements

- AWS account with appropriate permissions
- Service quotas for Trainium and Inferentia2 instances
- IAM permissions for EKS, EC2, VPC, EFS, S3

### Check Service Quotas

```bash
# Check Trainium quota
aws service-quotas get-service-quota \
    --service-code ec2 \
    --quota-code L-2C990F66 \
    --region us-west-2

# Check Inferentia2 quota
aws service-quotas get-service-quota \aws service-quotas list-requested-service-quota-change-history-by-quota \
    --service-code ec2 \
    --quota-code L-2C3B7624 \
    --region us-west-2
    --service-code ec2 \
    --quota-code L-B5D13A74 \
    --region us-west-2
```

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/your-org/EKS-Trainium-Inferentia2.git
cd EKS-Trainium-Inferentia2
```

### 2. Configure AWS Credentials

```bash
aws configure
# Or use environment variables:
export AWS_ACCESS_KEY_ID=your-access-key
export AWS_SECRET_ACCESS_KEY=your-secret-key
export AWS_REGION=us-west-2
```

### 3. Deploy Infrastructure

```bash
# Initialize and apply Terraform
cd terraform
terraform init
terraform plan
terraform apply

# Configure kubectl
aws eks update-kubeconfig --region us-west-2 --name eks-neuron-demo-demo-cluster
```

### 4. Deploy Kubernetes Resources

```bash
# Deploy all resources
./scripts/deploy.sh

# Or deploy step by step:
kubectl apply -f kubernetes/namespaces.yaml
kubectl apply -f kubernetes/neuron-device-plugin.yaml
kubectl apply -f kubernetes/training/
kubectl apply -f kubernetes/inference/
```

### 5. Verify Deployment

```bash
# Check nodes
kubectl get nodes -L node-type

# Check Neuron devices
kubectl get nodes -o jsonpath='{.items[*].status.allocatable.aws\.amazon\.com/neuron}'

# Check pods
kubectl get pods -A
```

## Project Structure

```
EKS-Trainium-Inferentia2/
├── terraform/                  # Infrastructure as Code
│   ├── main.tf                # Provider and locals
│   ├── variables.tf           # Input variables
│   ├── outputs.tf             # Output values
│   ├── vpc.tf                 # VPC and networking
│   ├── eks.tf                 # EKS cluster
│   ├── node-groups.tf         # Trainium/Inferentia2 node groups
│   ├── storage.tf             # EFS and S3
│   └── iam.tf                 # IAM roles and policies
│
├── kubernetes/                 # Kubernetes manifests
│   ├── namespaces.yaml        # Namespace definitions
│   ├── neuron-device-plugin.yaml  # Neuron device plugin
│   ├── training/
│   │   ├── training-job.yaml  # Training Job for Mistral 7B
│   │   └── data-loader.yaml   # Data preparation job
│   └── inference/
│       ├── deployment.yaml    # Inference deployment
│       ├── service.yaml       # Service and ingress
│       └── hpa.yaml           # Horizontal Pod Autoscaler
│
├── docker/                     # Container images
│   ├── training/
│   │   ├── Dockerfile         # Training container
│   │   └── train.py           # Training script
│   └── inference/
│       ├── Dockerfile         # Inference container
│       ├── server.py          # FastAPI server
│       └── compile_model.py   # Model compilation
│
├── scripts/                    # Automation scripts
│   ├── deploy.sh              # Full deployment script
│   ├── compile-model.py       # Model compilation utility
│   ├── demo-inference.py      # Inference testing
│   └── demo-walkthrough.sh    # Live demo guide
│
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Training on Trainium

### Architecture

The training pipeline uses distributed data parallel training across 16 NeuronCores on a `trn1.32xlarge` instance:

- **Model**: Mistral 7B (configurable)
- **Framework**: PyTorch with Neuron XLA
- **Parallelism**: Tensor parallel (TP=8) + Pipeline parallel (PP=2)
- **Precision**: BF16 mixed precision
- **Memory**: Gradient checkpointing enabled

### Start Training

```bash
# Create HuggingFace token secret (optional, for gated models)
kubectl create secret generic huggingface-token \
    --from-literal=token=hf_xxxxx \
    -n ml-training

# Submit training job
kubectl apply -f kubernetes/training/training-job.yaml

# Monitor training
kubectl logs -f job/mistral-7b-training -n ml-training
```

### Training Configuration

Edit `kubernetes/training/training-job.yaml` to customize:

```yaml
data:
  MODEL_NAME: "mistralai/Mistral-7B-v0.1"
  BATCH_SIZE: "4"
  GRADIENT_ACCUMULATION_STEPS: "8"
  LEARNING_RATE: "2e-5"
  NUM_EPOCHS: "3"
  MAX_SEQ_LENGTH: "2048"
```

## Inference on Inferentia2

### Architecture

The inference service runs on Inferentia2 nodes with optimized model serving:

- **Compilation**: Models are pre-compiled using `optimum-neuron`
- **Serving**: FastAPI with async request handling
- **Batching**: Continuous batching for throughput
- **Scaling**: HPA based on CPU/memory utilization

### Deploy Inference

```bash
# Deploy inference service
kubectl apply -f kubernetes/inference/

# Check deployment
kubectl get pods -n ml-inference

# Get endpoint
kubectl get svc mistral-inference-external -n ml-inference
```

### Test Inference

```bash
# Port forward for local testing
kubectl port-forward svc/mistral-inference -n ml-inference 8000:80

# Health check
curl http://localhost:8000/health

# Generate text
curl -X POST http://localhost:8000/v1/generate \
    -H "Content-Type: application/json" \
    -d '{"prompt": "Explain machine learning:", "max_tokens": 100}'

# Run performance test
python scripts/demo-inference.py --endpoint http://localhost:8000
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/metrics` | GET | Prometheus metrics |
| `/v1/generate` | POST | Text generation |
| `/v1/chat/completions` | POST | OpenAI-compatible chat |

## Model Compilation

Compile models for Inferentia2 before deployment:

```bash
# On an Inferentia2 instance
python scripts/compile-model.py \
    --model mistralai/Mistral-7B-v0.1 \
    --output /models/compiled/mistral-7b-neuron \
    --cores 2 \
    --seq-length 4096
```

## Demo Walkthrough

For live presentations, use the interactive demo script:

```bash
./scripts/demo-walkthrough.sh
```

This provides a menu-driven walkthrough of:
1. Infrastructure overview
2. Cluster status
3. Neuron device discovery
4. Training job submission
5. Inference deployment
6. Live inference testing
7. Monitoring and metrics

## Cost Comparison

| Instance Type | Hourly Cost | Use Case | Neuron Devices |
|---------------|-------------|----------|----------------|
| trn1.32xlarge | $21.50 | Training | 16 NeuronCores |
| inf2.xlarge | $0.76 | Inference | 2 NeuronCores |
| p4d.24xlarge | $32.77 | Training (GPU) | 8x A100 |
| g5.xlarge | $1.01 | Inference (GPU) | 1x A10G |

**Potential savings**: 40-60% compared to equivalent GPU instances.

## Monitoring

### Prometheus Metrics

The inference service exposes metrics at `/metrics`:

- `inference_requests_total`: Total requests by endpoint and status
- `inference_request_duration_seconds`: Request latency histogram
- `inference_tokens_generated_total`: Total tokens generated
- `inference_model_loaded`: Model loading status
- `inference_active_requests`: Current active requests

### CloudWatch Integration

Neuron metrics are automatically exported to CloudWatch:

```bash
aws cloudwatch get-metric-statistics \
    --namespace NeuronMetrics \
    --metric-name NeuronCoreUtilization \
    --dimensions Name=InstanceId,Value=i-xxxxx \
    --start-time $(date -u -d '1 hour ago' +%Y-%m-%dT%H:%M:%SZ) \
    --end-time $(date -u +%Y-%m-%dT%H:%M:%SZ) \
    --period 300 \
    --statistics Average
```

## Cleanup

```bash
# Destroy everything
./scripts/deploy.sh --destroy

# Or manually:
kubectl delete -f kubernetes/inference/
kubectl delete -f kubernetes/training/
kubectl delete -f kubernetes/neuron-device-plugin.yaml
kubectl delete -f kubernetes/namespaces.yaml

cd terraform
terraform destroy
```

## Troubleshooting

### Common Issues

1. **Neuron devices not discovered**
   ```bash
   # Check device plugin
   kubectl logs -n kube-system -l app.kubernetes.io/name=neuron-device-plugin
   
   # Verify node labels
   kubectl get nodes -L aws.amazon.com/neuron
   ```

2. **Training job stuck in pending**
   ```bash
   # Check node availability
   kubectl describe node -l node-type=trainium
   
   # Check resource requests
   kubectl describe pod -n ml-training
   ```

3. **Inference latency issues**
   ```bash
   # Check NeuronCore utilization
   kubectl exec -it <pod> -- neuron-top
   
   # Check memory pressure
   kubectl top pods -n ml-inference
   ```

### Useful Commands

```bash
# Check Neuron runtime
kubectl exec -it <pod> -- neuron-ls

# Monitor NeuronCore utilization
kubectl exec -it <pod> -- neuron-top

# Check compilation cache
kubectl exec -it <pod> -- ls -la /var/tmp/neuron-compile-cache/
```

## Resources

- [AWS Neuron SDK Documentation](https://awsdocs-neuron.readthedocs-hosted.com/)
- [Optimum Neuron (HuggingFace)](https://huggingface.co/docs/optimum-neuron/)
- [Amazon EKS Best Practices](https://aws.github.io/aws-eks-best-practices/)
- [Trainium Training Guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/arch/neuron-features/collective-communication.html)

## Contributing

Contributions are welcome! Please read our contributing guidelines and submit pull requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- AWS Neuron Team
- HuggingFace Optimum Team
- Mistral AI for the model weights

