# =============================================================================
# Storage Configuration - EFS for Shared Model Storage
# =============================================================================

# -----------------------------------------------------------------------------
# EFS File System
# -----------------------------------------------------------------------------

resource "aws_efs_file_system" "models" {
  creation_token   = "${local.name}-models"
  encrypted        = true
  throughput_mode  = var.efs_throughput_mode
  performance_mode = "generalPurpose"

  lifecycle_policy {
    transition_to_ia = "AFTER_30_DAYS"
  }

  lifecycle_policy {
    transition_to_primary_storage_class = "AFTER_1_ACCESS"
  }

  tags = merge(local.common_tags, {
    Name = "${local.name}-models-efs"
  })
}

# -----------------------------------------------------------------------------
# EFS Mount Targets (one per AZ)
# -----------------------------------------------------------------------------

resource "aws_efs_mount_target" "models" {
  count = length(var.availability_zones)

  file_system_id  = aws_efs_file_system.models.id
  subnet_id       = module.vpc.private_subnets[count.index]
  security_groups = [aws_security_group.efs.id]
}

# -----------------------------------------------------------------------------
# EFS Access Points
# -----------------------------------------------------------------------------

# Access point for training checkpoints
resource "aws_efs_access_point" "training" {
  file_system_id = aws_efs_file_system.models.id

  posix_user {
    gid = 1000
    uid = 1000
  }

  root_directory {
    path = "/training"
    creation_info {
      owner_gid   = 1000
      owner_uid   = 1000
      permissions = "755"
    }
  }

  tags = merge(local.common_tags, {
    Name = "${local.name}-training-ap"
  })
}

# Access point for model artifacts
resource "aws_efs_access_point" "models" {
  file_system_id = aws_efs_file_system.models.id

  posix_user {
    gid = 1000
    uid = 1000
  }

  root_directory {
    path = "/models"
    creation_info {
      owner_gid   = 1000
      owner_uid   = 1000
      permissions = "755"
    }
  }

  tags = merge(local.common_tags, {
    Name = "${local.name}-models-ap"
  })
}

# Access point for compiled models (Neuron)
resource "aws_efs_access_point" "compiled" {
  file_system_id = aws_efs_file_system.models.id

  posix_user {
    gid = 1000
    uid = 1000
  }

  root_directory {
    path = "/compiled"
    creation_info {
      owner_gid   = 1000
      owner_uid   = 1000
      permissions = "755"
    }
  }

  tags = merge(local.common_tags, {
    Name = "${local.name}-compiled-ap"
  })
}

# -----------------------------------------------------------------------------
# S3 Bucket for Training Data and Model Artifacts
# -----------------------------------------------------------------------------

resource "aws_s3_bucket" "models" {
  bucket = "${local.name}-models-${data.aws_caller_identity.current.account_id}"

  tags = merge(local.common_tags, {
    Name = "${local.name}-models"
  })
}

resource "aws_s3_bucket_versioning" "models" {
  bucket = aws_s3_bucket.models.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "models" {
  bucket = aws_s3_bucket.models.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "models" {
  bucket = aws_s3_bucket.models.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# Create folder structure in S3
resource "aws_s3_object" "training_data" {
  bucket = aws_s3_bucket.models.id
  key    = "training-data/"
}

resource "aws_s3_object" "model_checkpoints" {
  bucket = aws_s3_bucket.models.id
  key    = "checkpoints/"
}

resource "aws_s3_object" "compiled_models" {
  bucket = aws_s3_bucket.models.id
  key    = "compiled-models/"
}

# -----------------------------------------------------------------------------
# Kubernetes Storage Classes and PVs
# -----------------------------------------------------------------------------

resource "kubernetes_storage_class" "efs" {
  metadata {
    name = "efs-sc"
  }

  storage_provisioner = "efs.csi.aws.com"
  reclaim_policy      = "Retain"
  volume_binding_mode = "Immediate"

  parameters = {
    provisioningMode = "efs-ap"
    fileSystemId     = aws_efs_file_system.models.id
    directoryPerms   = "755"
    uid              = "1000"
    gid              = "1000"
  }

  depends_on = [module.eks]
}

# Persistent Volume for Training
resource "kubernetes_persistent_volume" "training" {
  metadata {
    name = "training-pv"
  }

  spec {
    capacity = {
      storage = "100Gi"
    }
    volume_mode        = "Filesystem"
    access_modes       = ["ReadWriteMany"]
    storage_class_name = kubernetes_storage_class.efs.metadata[0].name

    persistent_volume_source {
      csi {
        driver        = "efs.csi.aws.com"
        volume_handle = "${aws_efs_file_system.models.id}::${aws_efs_access_point.training.id}"
      }
    }
  }

  depends_on = [aws_efs_mount_target.models]
}

# Persistent Volume for Compiled Models
resource "kubernetes_persistent_volume" "compiled" {
  metadata {
    name = "compiled-models-pv"
  }

  spec {
    capacity = {
      storage = "100Gi"
    }
    volume_mode        = "Filesystem"
    access_modes       = ["ReadWriteMany"]
    storage_class_name = kubernetes_storage_class.efs.metadata[0].name

    persistent_volume_source {
      csi {
        driver        = "efs.csi.aws.com"
        volume_handle = "${aws_efs_file_system.models.id}::${aws_efs_access_point.compiled.id}"
      }
    }
  }

  depends_on = [aws_efs_mount_target.models]
}

