# =============================================================================
# IAM Roles and Policies for EKS Node Groups
# =============================================================================

# -----------------------------------------------------------------------------
# Node Group IAM Role
# -----------------------------------------------------------------------------

resource "aws_iam_role" "node_group" {
  name = "${local.name}-node-group-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action = "sts:AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "ec2.amazonaws.com"
        }
      }
    ]
  })

  tags = local.common_tags
}

# Attach required policies for EKS worker nodes
resource "aws_iam_role_policy_attachment" "node_group_AmazonEKSWorkerNodePolicy" {
  policy_arn = "arn:${data.aws_partition.current.partition}:iam::aws:policy/AmazonEKSWorkerNodePolicy"
  role       = aws_iam_role.node_group.name
}

resource "aws_iam_role_policy_attachment" "node_group_AmazonEKS_CNI_Policy" {
  policy_arn = "arn:${data.aws_partition.current.partition}:iam::aws:policy/AmazonEKS_CNI_Policy"
  role       = aws_iam_role.node_group.name
}

resource "aws_iam_role_policy_attachment" "node_group_AmazonEC2ContainerRegistryReadOnly" {
  policy_arn = "arn:${data.aws_partition.current.partition}:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly"
  role       = aws_iam_role.node_group.name
}

resource "aws_iam_role_policy_attachment" "node_group_AmazonSSMManagedInstanceCore" {
  policy_arn = "arn:${data.aws_partition.current.partition}:iam::aws:policy/AmazonSSMManagedInstanceCore"
  role       = aws_iam_role.node_group.name
}

# -----------------------------------------------------------------------------
# Custom Policy for S3 Access (model and data storage)
# -----------------------------------------------------------------------------

resource "aws_iam_policy" "s3_model_access" {
  name        = "${local.name}-s3-model-access"
  description = "Policy for accessing model artifacts and training data in S3"

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:ListBucket"
        ]
        Resource = [
          "arn:${data.aws_partition.current.partition}:s3:::${local.name}-*",
          "arn:${data.aws_partition.current.partition}:s3:::${local.name}-*/*"
        ]
      }
    ]
  })

  tags = local.common_tags
}

resource "aws_iam_role_policy_attachment" "node_group_s3_access" {
  policy_arn = aws_iam_policy.s3_model_access.arn
  role       = aws_iam_role.node_group.name
}

# -----------------------------------------------------------------------------
# CloudWatch Policy for Neuron Metrics
# -----------------------------------------------------------------------------

resource "aws_iam_policy" "cloudwatch_neuron_metrics" {
  name        = "${local.name}-cloudwatch-neuron-metrics"
  description = "Policy for publishing Neuron metrics to CloudWatch"

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "cloudwatch:PutMetricData",
          "cloudwatch:GetMetricData",
          "cloudwatch:GetMetricStatistics",
          "cloudwatch:ListMetrics"
        ]
        Resource = "*"
        Condition = {
          StringEquals = {
            "cloudwatch:namespace" = [
              "NeuronMetrics",
              "ContainerInsights"
            ]
          }
        }
      },
      {
        Effect = "Allow"
        Action = [
          "logs:CreateLogGroup",
          "logs:CreateLogStream",
          "logs:PutLogEvents",
          "logs:DescribeLogGroups",
          "logs:DescribeLogStreams"
        ]
        Resource = "arn:${data.aws_partition.current.partition}:logs:*:*:log-group:/aws/eks/${local.cluster_name}/*"
      }
    ]
  })

  tags = local.common_tags
}

resource "aws_iam_role_policy_attachment" "node_group_cloudwatch" {
  policy_arn = aws_iam_policy.cloudwatch_neuron_metrics.arn
  role       = aws_iam_role.node_group.name
}

# -----------------------------------------------------------------------------
# IRSA for Training Workloads
# -----------------------------------------------------------------------------

module "training_irsa" {
  source  = "terraform-aws-modules/iam/aws//modules/iam-role-for-service-accounts-eks"
  version = "~> 5.0"

  role_name = "${local.name}-training-workload"

  oidc_providers = {
    main = {
      provider_arn               = module.eks.oidc_provider_arn
      namespace_service_accounts = ["ml-training:training-sa"]
    }
  }

  role_policy_arns = {
    s3_access = aws_iam_policy.s3_model_access.arn
  }

  tags = local.common_tags
}

# -----------------------------------------------------------------------------
# IRSA for Inference Workloads
# -----------------------------------------------------------------------------

module "inference_irsa" {
  source  = "terraform-aws-modules/iam/aws//modules/iam-role-for-service-accounts-eks"
  version = "~> 5.0"

  role_name = "${local.name}-inference-workload"

  oidc_providers = {
    main = {
      provider_arn               = module.eks.oidc_provider_arn
      namespace_service_accounts = ["ml-inference:inference-sa"]
    }
  }

  role_policy_arns = {
    s3_access = aws_iam_policy.s3_model_access.arn
  }

  tags = local.common_tags
}

