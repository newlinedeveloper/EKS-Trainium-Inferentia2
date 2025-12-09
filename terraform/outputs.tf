# =============================================================================
# Terraform Outputs
# =============================================================================

# -----------------------------------------------------------------------------
# VPC Outputs
# -----------------------------------------------------------------------------

output "vpc_id" {
  description = "VPC ID"
  value       = module.vpc.vpc_id
}

output "private_subnets" {
  description = "List of private subnet IDs"
  value       = module.vpc.private_subnets
}

output "public_subnets" {
  description = "List of public subnet IDs"
  value       = module.vpc.public_subnets
}

# -----------------------------------------------------------------------------
# EKS Cluster Outputs
# -----------------------------------------------------------------------------

output "cluster_name" {
  description = "EKS cluster name"
  value       = module.eks.cluster_name
}

output "cluster_endpoint" {
  description = "EKS cluster API endpoint"
  value       = module.eks.cluster_endpoint
}

output "cluster_version" {
  description = "EKS cluster Kubernetes version"
  value       = module.eks.cluster_version
}

output "cluster_oidc_provider_arn" {
  description = "OIDC provider ARN for IRSA"
  value       = module.eks.oidc_provider_arn
}

output "cluster_certificate_authority_data" {
  description = "Base64 encoded cluster CA certificate"
  value       = module.eks.cluster_certificate_authority_data
  sensitive   = true
}

# -----------------------------------------------------------------------------
# Node Group Outputs
# -----------------------------------------------------------------------------

output "system_node_group_arn" {
  description = "System node group ARN"
  value       = aws_eks_node_group.system.arn
}

output "trainium_node_group_arn" {
  description = "Trainium node group ARN"
  value       = aws_eks_node_group.trainium.arn
}

output "inferentia_node_group_arn" {
  description = "Inferentia2 node group ARN"
  value       = aws_eks_node_group.inferentia.arn
}

# -----------------------------------------------------------------------------
# Storage Outputs
# -----------------------------------------------------------------------------

output "efs_file_system_id" {
  description = "EFS file system ID for model storage"
  value       = aws_efs_file_system.models.id
}

output "efs_file_system_dns" {
  description = "EFS file system DNS name"
  value       = aws_efs_file_system.models.dns_name
}

output "s3_bucket_name" {
  description = "S3 bucket name for model artifacts"
  value       = aws_s3_bucket.models.id
}

output "s3_bucket_arn" {
  description = "S3 bucket ARN for model artifacts"
  value       = aws_s3_bucket.models.arn
}

# -----------------------------------------------------------------------------
# IRSA Outputs
# -----------------------------------------------------------------------------

output "training_irsa_role_arn" {
  description = "IAM role ARN for training workloads"
  value       = module.training_irsa.iam_role_arn
}

output "inference_irsa_role_arn" {
  description = "IAM role ARN for inference workloads"
  value       = module.inference_irsa.iam_role_arn
}

# -----------------------------------------------------------------------------
# kubectl Configuration
# -----------------------------------------------------------------------------

output "configure_kubectl" {
  description = "Command to configure kubectl"
  value       = "aws eks update-kubeconfig --region ${var.aws_region} --name ${module.eks.cluster_name}"
}

# -----------------------------------------------------------------------------
# Demo Information
# -----------------------------------------------------------------------------

output "demo_info" {
  description = "Summary information for the demo"
  value = <<-EOT
    
    ============================================================
    EKS Trainium & Inferentia2 Demo - Deployment Complete
    ============================================================
    
    Cluster Name: ${module.eks.cluster_name}
    Region: ${var.aws_region}
    
    Node Groups:
    - System:     ${var.system_node_desired_size} x ${var.system_node_instance_type}
    - Trainium:   ${var.trainium_node_desired_size} x ${var.trainium_instance_type}
    - Inferentia: ${var.inferentia_node_desired_size} x ${var.inferentia_instance_type}
    
    Storage:
    - EFS ID: ${aws_efs_file_system.models.id}
    - S3 Bucket: ${aws_s3_bucket.models.id}
    
    Next Steps:
    1. Configure kubectl: aws eks update-kubeconfig --region ${var.aws_region} --name ${module.eks.cluster_name}
    2. Deploy Neuron device plugin: kubectl apply -f kubernetes/neuron-device-plugin.yaml
    3. Deploy training job: kubectl apply -f kubernetes/training/
    4. Deploy inference: kubectl apply -f kubernetes/inference/
    
    ============================================================
  EOT
}

