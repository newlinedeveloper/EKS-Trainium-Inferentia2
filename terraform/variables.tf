# =============================================================================
# EKS Trainium & Inferentia2 Demo - Variables
# =============================================================================

variable "aws_region" {
  description = "AWS region for deployment"
  type        = string
  default     = "us-west-2"
}

variable "project_name" {
  description = "Project name used for resource naming"
  type        = string
  default     = "eks-neuron-demo"
}

variable "environment" {
  description = "Environment name (dev, staging, prod)"
  type        = string
  default     = "demo"
}

# VPC Configuration
variable "vpc_cidr" {
  description = "CIDR block for VPC"
  type        = string
  default     = "10.0.0.0/16"
}

variable "availability_zones" {
  description = "List of availability zones"
  type        = list(string)
  default     = ["us-west-2a", "us-west-2b"]
}

# EKS Configuration
variable "cluster_version" {
  description = "Kubernetes version for EKS cluster"
  type        = string
  default     = "1.29"
}

variable "cluster_endpoint_public_access" {
  description = "Enable public access to EKS API endpoint"
  type        = bool
  default     = true
}

# Node Group Configuration - System Nodes
variable "system_node_instance_type" {
  description = "Instance type for system node group"
  type        = string
  default     = "m5.large"
}

variable "system_node_desired_size" {
  description = "Desired number of system nodes"
  type        = number
  default     = 2
}

variable "system_node_min_size" {
  description = "Minimum number of system nodes"
  type        = number
  default     = 1
}

variable "system_node_max_size" {
  description = "Maximum number of system nodes"
  type        = number
  default     = 4
}

# Node Group Configuration - Trainium (Training)
variable "trainium_instance_type" {
  description = "Instance type for Trainium node group"
  type        = string
  default     = "trn1.32xlarge"
}

variable "trainium_node_desired_size" {
  description = "Desired number of Trainium nodes"
  type        = number
  default     = 1
}

variable "trainium_node_min_size" {
  description = "Minimum number of Trainium nodes"
  type        = number
  default     = 0
}

variable "trainium_node_max_size" {
  description = "Maximum number of Trainium nodes"
  type        = number
  default     = 2
}

# Node Group Configuration - Inferentia2 (Inference)
variable "inferentia_instance_type" {
  description = "Instance type for Inferentia2 node group"
  type        = string
  default     = "inf2.xlarge"
}

variable "inferentia_node_desired_size" {
  description = "Desired number of Inferentia2 nodes"
  type        = number
  default     = 2
}

variable "inferentia_node_min_size" {
  description = "Minimum number of Inferentia2 nodes"
  type        = number
  default     = 1
}

variable "inferentia_node_max_size" {
  description = "Maximum number of Inferentia2 nodes"
  type        = number
  default     = 4
}

# EFS Configuration
variable "efs_throughput_mode" {
  description = "EFS throughput mode"
  type        = string
  default     = "elastic"
}

# Tags
variable "tags" {
  description = "Common tags for all resources"
  type        = map(string)
  default = {
    Project     = "EKS-Neuron-Demo"
    ManagedBy   = "Terraform"
    Purpose     = "LLM-Training-Inference"
  }
}

