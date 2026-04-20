#!/bin/bash
# Create AWS EC2 GPU instance for FAANTRA training

set -e

INSTANCE_NAME="${INSTANCE_NAME:-faantra-training}"
REGION="${REGION:-ap-northeast-1}"
INSTANCE_TYPE="${INSTANCE_TYPE:-g4dn.2xlarge}"  # T4 GPU, 8 vCPU, 32GB RAM
VOLUME_SIZE="${VOLUME_SIZE:-250}"  # GB (224p: ~101GB frames + OS + code + checkpoints)
KEY_NAME="${KEY_NAME:-faantra-training-key}"
SECURITY_GROUP_NAME="${SECURITY_GROUP_NAME:-faantra-training-sg}"

# Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) - ap-northeast-1
AMI_ID="${AMI_ID:-ami-04c25ad3b2917aea0}"

echo "========================================="
echo "Creating AWS EC2 GPU Instance: $INSTANCE_NAME"
echo "========================================="
echo "Region:        $REGION"
echo "Instance Type: $INSTANCE_TYPE (T4 GPU)"
echo "Volume Size:   ${VOLUME_SIZE}GB"
echo "AMI:           $AMI_ID (Deep Learning Ubuntu 22.04)"
echo "========================================="

# Create key pair if not exists
if ! aws ec2 describe-key-pairs --key-name $KEY_NAME --region $REGION &>/dev/null; then
    echo "Creating key pair: $KEY_NAME"
    aws ec2 create-key-pair \
        --key-name $KEY_NAME \
        --region $REGION \
        --query 'KeyMaterial' \
        --output text > ~/.ssh/${KEY_NAME}.pem
    chmod 400 ~/.ssh/${KEY_NAME}.pem
    echo "✓ Key pair created: ~/.ssh/${KEY_NAME}.pem"
else
    echo "✓ Key pair already exists: $KEY_NAME"
fi

# Create security group if not exists
SG_ID=$(aws ec2 describe-security-groups \
    --filters "Name=group-name,Values=$SECURITY_GROUP_NAME" \
    --region $REGION \
    --query 'SecurityGroups[0].GroupId' \
    --output text 2>/dev/null)

if [ "$SG_ID" = "None" ] || [ -z "$SG_ID" ]; then
    echo "Creating security group: $SECURITY_GROUP_NAME"
    VPC_ID=$(aws ec2 describe-vpcs \
        --filters "Name=isDefault,Values=true" \
        --region $REGION \
        --query 'Vpcs[0].VpcId' \
        --output text)

    SG_ID=$(aws ec2 create-security-group \
        --group-name $SECURITY_GROUP_NAME \
        --description "Security group for FAANTRA training" \
        --vpc-id $VPC_ID \
        --region $REGION \
        --query 'GroupId' \
        --output text)

    aws ec2 authorize-security-group-ingress \
        --group-id $SG_ID \
        --protocol tcp \
        --port 22 \
        --cidr 0.0.0.0/0 \
        --region $REGION

    echo "✓ Security group created: $SG_ID"
else
    echo "✓ Security group already exists: $SG_ID"
fi

# Check if instance already exists
EXISTING_INSTANCE=$(aws ec2 describe-instances \
    --filters "Name=tag:Name,Values=$INSTANCE_NAME" "Name=instance-state-name,Values=running,stopped,stopping,pending" \
    --region $REGION \
    --query 'Reservations[0].Instances[0].InstanceId' \
    --output text 2>/dev/null)

if [ "$EXISTING_INSTANCE" != "None" ] && [ -n "$EXISTING_INSTANCE" ]; then
    echo "Instance $INSTANCE_NAME already exists: $EXISTING_INSTANCE"
    echo "Terminate and recreate? (y/N)"
    read -r response
    if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
        aws ec2 terminate-instances --instance-ids $EXISTING_INSTANCE --region $REGION
        echo "Waiting for termination..."
        aws ec2 wait instance-terminated --instance-ids $EXISTING_INSTANCE --region $REGION
    else
        echo "Exiting without changes."
        exit 0
    fi
fi

# Create instance
echo "Creating EC2 instance..."
INSTANCE_ID=$(aws ec2 run-instances \
    --image-id $AMI_ID \
    --instance-type $INSTANCE_TYPE \
    --key-name $KEY_NAME \
    --security-group-ids $SG_ID \
    --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$VOLUME_SIZE,\"VolumeType\":\"gp3\"}}]" \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$INSTANCE_NAME}]" \
    --region $REGION \
    --query 'Instances[0].InstanceId' \
    --output text)

echo "✓ Instance created: $INSTANCE_ID"
echo "Waiting for instance to be running..."
aws ec2 wait instance-running --instance-ids $INSTANCE_ID --region $REGION

PUBLIC_IP=$(aws ec2 describe-instances \
    --instance-ids $INSTANCE_ID \
    --region $REGION \
    --query 'Reservations[0].Instances[0].PublicIpAddress' \
    --output text)

echo "========================================="
echo "Instance ready!"
echo "  Instance ID: $INSTANCE_ID"
echo "  Public IP:   $PUBLIC_IP"
echo "  Key file:    ~/.ssh/${KEY_NAME}.pem"
echo "========================================="
echo ""
echo "Waiting 60 seconds for SSH to be ready..."
sleep 60

ssh -i ~/.ssh/${KEY_NAME}.pem \
    -o StrictHostKeyChecking=no \
    ubuntu@$PUBLIC_IP \
    "echo 'SSH OK'"

# SOCCERNET_PASSWORD をEC2に転送（~/.zshrc等から取得済みの場合）
if [ -n "$SOCCERNET_PASSWORD" ]; then
    ssh -i ~/.ssh/${KEY_NAME}.pem -o StrictHostKeyChecking=no ubuntu@$PUBLIC_IP \
        "echo 'export SOCCERNET_PASSWORD=\"$SOCCERNET_PASSWORD\"' > ~/.bashrc_faantra"
    echo "✓ SOCCERNET_PASSWORD を EC2 の ~/.bashrc_faantra に保存しました"
else
    echo "⚠ SOCCERNET_PASSWORD が未設定です。~/.zshrc に設定されているか確認してください。"
fi

echo ""
echo "Next steps:"
echo ""
echo "1. Upload code (--checksum で内容比較し確実に上書き):"
echo "   rsync -avz --checksum --exclude '.git' --exclude '__pycache__' --exclude 'venv' \\"
echo "     --exclude 'save/' --exclude '__marimo__' --exclude 'data/soccernetballanticipation/224p/' \\"
echo "     /Users/heste/workspace/FAANTRA/ \\"
echo "     -e \"ssh -i ~/.ssh/${KEY_NAME}.pem\" \\"
echo "     ubuntu@${PUBLIC_IP}:~/faantra/"
echo ""
echo "2. SSH and setup:"
echo "   ssh -i ~/.ssh/${KEY_NAME}.pem ubuntu@${PUBLIC_IP}"
echo "   cd ~/faantra && bash .claude/skills/setup-aws-ec2/setup_instance.sh"
echo ""
echo "3. Run pipeline (data download + training):"
echo "   bash .claude/skills/setup-aws-ec2/run_pipeline.sh"
echo ""
echo "To stop (save costs):"
echo "  aws ec2 stop-instances --instance-ids $INSTANCE_ID --region $REGION"
echo ""
echo "To terminate (delete):"
echo "  aws ec2 terminate-instances --instance-ids $INSTANCE_ID --region $REGION"

# Save instance info
cat > ~/.aws_faantra_instance_info.sh <<EOF
#!/bin/bash
export FAANTRA_INSTANCE_ID="$INSTANCE_ID"
export FAANTRA_INSTANCE_IP="$PUBLIC_IP"
export FAANTRA_KEY_FILE="$HOME/.ssh/${KEY_NAME}.pem"
export FAANTRA_REGION="$REGION"
EOF
echo ""
echo "Instance info saved to: ~/.aws_faantra_instance_info.sh"
echo "  source ~/.aws_faantra_instance_info.sh"
