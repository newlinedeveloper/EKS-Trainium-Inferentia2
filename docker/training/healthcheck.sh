#!/bin/bash
# =============================================================================
# Health check script for Trainium training container
# =============================================================================

set -e

# Check if Neuron devices are available
if ! neuron-ls > /dev/null 2>&1; then
    echo "ERROR: Neuron devices not found"
    exit 1
fi

# Check if NeuronCores are visible
NEURON_CORES=$(neuron-ls | grep -c "NEURONCORE" || true)
if [ "$NEURON_CORES" -eq 0 ]; then
    echo "ERROR: No NeuronCores available"
    exit 1
fi

echo "Health check passed: $NEURON_CORES NeuronCores available"
exit 0

