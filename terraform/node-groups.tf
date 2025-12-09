# =============================================================================
# EKS Node Groups - System, Trainium, and Inferentia2
# =============================================================================

# -----------------------------------------------------------------------------
# System Node Group (for cluster services)
# -----------------------------------------------------------------------------

resource "aws_eks_node_group" "system" {
  cluster_name    = module.eks.cluster_name
  node_group_name = "${local.name}-system"
  node_role_arn   = aws_iam_role.node_group.arn
  subnet_ids      = module.vpc.private_subnets

  instance_types = [var.system_node_instance_type]
  capacity_type  = "ON_DEMAND"

  scaling_config {
    desired_size = var.system_node_desired_size
    min_size     = var.system_node_min_size
    max_size     = var.system_node_max_size
  }

  update_config {
    max_unavailable = 1
  }

  labels = {
    "node-type" = "system"
    "workload"  = "general"
  }

  tags = merge(local.common_tags, {
    Name = "${local.name}-system-node"
  })

  depends_on = [
    aws_iam_role_policy_attachment.node_group_AmazonEKSWorkerNodePolicy,
    aws_iam_role_policy_attachment.node_group_AmazonEKS_CNI_Policy,
    aws_iam_role_policy_attachment.node_group_AmazonEC2ContainerRegistryReadOnly,
  ]
}

# -----------------------------------------------------------------------------
# Trainium Node Group (for training workloads)
# -----------------------------------------------------------------------------

resource "aws_eks_node_group" "trainium" {
  cluster_name    = module.eks.cluster_name
  node_group_name = "${local.name}-trainium"
  node_role_arn   = aws_iam_role.node_group.arn
  subnet_ids      = module.vpc.private_subnets

  # Use custom launch template for Neuron AMI
  launch_template {
    id      = aws_launch_template.trainium.id
    version = aws_launch_template.trainium.latest_version
  }

  instance_types = [var.trainium_instance_type]
  capacity_type  = "ON_DEMAND"

  scaling_config {
    desired_size = var.trainium_node_desired_size
    min_size     = var.trainium_node_min_size
    max_size     = var.trainium_node_max_size
  }

  update_config {
    max_unavailable = 1
  }

  labels = {
    "node-type"                     = "trainium"
    "workload"                      = "training"
    "aws.amazon.com/neuron"         = "true"
    "aws.amazon.com/neuroncore"     = "16"  # trn1.32xlarge has 16 NeuronCores
    "aws.amazon.com/neuron-device"  = "8"   # trn1.32xlarge has 8 Trainium chips
  }

  taint {
    key    = "aws.amazon.com/neuron"
    value  = "true"
    effect = "NO_SCHEDULE"
  }

  tags = merge(local.common_tags, {
    Name     = "${local.name}-trainium-node"
    Workload = "training"
  })

  depends_on = [
    aws_iam_role_policy_attachment.node_group_AmazonEKSWorkerNodePolicy,
    aws_iam_role_policy_attachment.node_group_AmazonEKS_CNI_Policy,
    aws_iam_role_policy_attachment.node_group_AmazonEC2ContainerRegistryReadOnly,
  ]
}

# -----------------------------------------------------------------------------
# Inferentia2 Node Group (for inference workloads)
# -----------------------------------------------------------------------------

resource "aws_eks_node_group" "inferentia" {
  cluster_name    = module.eks.cluster_name
  node_group_name = "${local.name}-inferentia"
  node_role_arn   = aws_iam_role.node_group.arn
  subnet_ids      = module.vpc.private_subnets

  # Use custom launch template for Neuron AMI
  launch_template {
    id      = aws_launch_template.inferentia.id
    version = aws_launch_template.inferentia.latest_version
  }

  instance_types = [var.inferentia_instance_type]
  capacity_type  = "ON_DEMAND"

  scaling_config {
    desired_size = var.inferentia_node_desired_size
    min_size     = var.inferentia_node_min_size
    max_size     = var.inferentia_node_max_size
  }

  update_config {
    max_unavailable = 1
  }

  labels = {
    "node-type"                     = "inferentia"
    "workload"                      = "inference"
    "aws.amazon.com/neuron"         = "true"
    "aws.amazon.com/neuroncore"     = "2"   # inf2.xlarge has 2 NeuronCores
    "aws.amazon.com/neuron-device"  = "1"   # inf2.xlarge has 1 Inferentia2 chip
  }

  taint {
    key    = "aws.amazon.com/neuron"
    value  = "true"
    effect = "NO_SCHEDULE"
  }

  tags = merge(local.common_tags, {
    Name     = "${local.name}-inferentia-node"
    Workload = "inference"
  })

  depends_on = [
    aws_iam_role_policy_attachment.node_group_AmazonEKSWorkerNodePolicy,
    aws_iam_role_policy_attachment.node_group_AmazonEKS_CNI_Policy,
    aws_iam_role_policy_attachment.node_group_AmazonEC2ContainerRegistryReadOnly,
  ]
}

# -----------------------------------------------------------------------------
# Launch Templates for Neuron Nodes
# -----------------------------------------------------------------------------

resource "aws_launch_template" "trainium" {
  name = "${local.name}-trainium-lt"

  # Use EKS-optimized Neuron AMI
  image_id = data.aws_ssm_parameter.eks_ami_neuron.value

  # EBS volume for model storage
  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      volume_size           = 500
      volume_type           = "gp3"
      iops                  = 3000
      throughput            = 125
      encrypted             = true
      delete_on_termination = true
    }
  }

  # Enable Elastic Fabric Adapter (EFA) for distributed training
  network_interfaces {
    associate_public_ip_address = false
    delete_on_termination       = true
    security_groups             = [module.eks.node_security_group_id]
    interface_type              = "efa"
  }

  # Metadata options
  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
    instance_metadata_tags      = "enabled"
  }

  # User data to bootstrap the node
  user_data = base64encode(<<-EOF
    #!/bin/bash
    set -ex
    
    # Configure Neuron runtime
    echo "Configuring Neuron runtime for Trainium..."
    
    # Set environment variables for Neuron
    cat >> /etc/environment << 'ENVEOF'
    NEURON_RT_VISIBLE_CORES=0-15
    NEURON_RT_NUM_CORES=16
    NEURON_RT_EXEC_TIMEOUT=300
    ENVEOF
    
    # Bootstrap EKS node
    /etc/eks/bootstrap.sh ${local.cluster_name} \
      --kubelet-extra-args '--node-labels=node-type=trainium,workload=training,aws.amazon.com/neuron=true'
  EOF
  )

  tag_specifications {
    resource_type = "instance"
    tags = merge(local.common_tags, {
      Name = "${local.name}-trainium-instance"
    })
  }

  tags = local.common_tags
}

resource "aws_launch_template" "inferentia" {
  name = "${local.name}-inferentia-lt"

  # Use EKS-optimized Neuron AMI
  image_id = data.aws_ssm_parameter.eks_ami_neuron.value

  # EBS volume for model storage
  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      volume_size           = 200
      volume_type           = "gp3"
      iops                  = 3000
      throughput            = 125
      encrypted             = true
      delete_on_termination = true
    }
  }

  # Metadata options
  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
    instance_metadata_tags      = "enabled"
  }

  # User data to bootstrap the node
  user_data = base64encode(<<-EOF
    #!/bin/bash
    set -ex
    
    # Configure Neuron runtime
    echo "Configuring Neuron runtime for Inferentia2..."
    
    # Set environment variables for Neuron
    cat >> /etc/environment << 'ENVEOF'
    NEURON_RT_VISIBLE_CORES=0-1
    NEURON_RT_NUM_CORES=2
    NEURON_RT_EXEC_TIMEOUT=120
    ENVEOF
    
    # Bootstrap EKS node
    /etc/eks/bootstrap.sh ${local.cluster_name} \
      --kubelet-extra-args '--node-labels=node-type=inferentia,workload=inference,aws.amazon.com/neuron=true'
  EOF
  )

  tag_specifications {
    resource_type = "instance"
    tags = merge(local.common_tags, {
      Name = "${local.name}-inferentia-instance"
    })
  }

  tags = local.common_tags
}

