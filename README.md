# MNIST Classification - Under 8K Parameters, 99.4% Accuracy

## 📊 Progress Tracker

| Model | Status | Parameters | Best Accuracy | Target Met | Epochs |
|-------|--------|------------|---------------|------------|--------|
| Model_1 | ✅ Complete | 7,590 | 97.09% | ❌ | 15 |
| Model_2 | ✅ Complete | 7,312 | 99.16% | ❌ | 15 |
| Model_3 | ✅ Complete | 7,980 | 99.51% | ✅ | 15 |

**Overall Target**: 99.4% accuracy, <8K params, ≤15 epochs
**Final Result**: ✅ **99.51%** (Model_3) - **TARGET ACHIEVED!**
**Achievement**: Exceeded target by 0.11% with 7,980 parameters at epoch 12

## Assignment Objective
Achieve **99.4% accuracy** on MNIST test dataset within **15 epochs** using **less than 8,000 parameters**.

## Project Structure
```
session_6/
├── README.md                 # This file - comprehensive documentation
├── model.py                  # All model architectures (Model_1, Model_2, Model_3)
├── train.py                  # Training script with configurable parameters
├── utils.py                  # Helper functions (data loading, visualization, etc.)
├── experiments/
│   ├── model1_logs.txt       # Training logs for Model 1
│   ├── model2_logs.txt       # Training logs for Model 2
│   └── model3_logs.txt       # Training logs for Model 3
└── results/
    └── summary.md            # Final results comparison
```

## Three-Step Implementation Strategy

### Step 1: Model_1 - Baseline Architecture ✅ COMPLETED
**Target**: Establish a lightweight baseline under 8K parameters (~98.5% accuracy)

**Architecture Design**:
```python
# Channel progression: 1 → 8 → 12 → 16 → 16 → 10
# Conv1: 1→8 (3x3), Conv2: 8→12 (3x3), MaxPool
# Conv3: 12→16 (3x3), Conv4: 16→16 (3x3), MaxPool
# FC: 256→10
# Dropout: 0.1 after first pool, 0.15 after second pool
```

**Receptive Field Calculation**:
```
Layer 1: Conv 3x3, RF = 3x3
Layer 2: Conv 3x3, RF = 5x5
Layer 3: MaxPool 2x2, RF = 6x6
Layer 4: Conv 3x3, RF = 10x10
Layer 5: Conv 3x3, RF = 14x14
Layer 6: MaxPool 2x2, RF = 16x16
Final RF: 16x16 (covers 57% of 28x28 input)
```

**Actual Result**:
- ✅ Parameters: **7,590** (under 8K limit)
- 📊 Best Accuracy: **97.09%** (slightly below 98.5% target)
- 📈 Training: Converged by epoch 9, plateaued at ~97%
- ⚡ Hardware: CPU training completed in ~4 minutes

**Analysis**:
- Successfully established baseline with <8K parameters
- Architecture is simple but effective for parameter budget
- Accuracy plateaus at 97%, indicating need for architectural improvements
- Learning rate schedule (StepLR) may be limiting factor

### Step 2: Model_2 - Enhanced Architecture (Target: <8K params, ~99.0% accuracy)
**Target**: Improve feature extraction while maintaining parameter limit
**Architecture Improvements**:
```python
# Channel progression: 1 → 10 → 16 → 24 → 32 → 10
# Add batch normalization for stability
# Implement progressive dropout (0.05 → 0.10 → 0.15)
# Use 1x1 convolutions for channel mixing
```

**Receptive Field Calculation**:
```
Layer 1: Conv 3x3, RF = 3x3
Layer 2: Conv 3x3, RF = 5x5
Layer 3: MaxPool 2x2, RF = 6x6
Layer 4: Conv 3x3, RF = 10x10
Layer 5: Conv 1x1, RF = 10x10 (channel mixing)
Layer 6: Conv 3x3, RF = 14x14
Layer 7: MaxPool 2x2, RF = 16x16
Layer 8: Conv 1x1, RF = 16x16
Final RF: 16x16 with better feature mixing
```

**Expected Result**:
- Parameters: ~7,800
- Accuracy: 98.9-99.1%
- Analysis: Better feature extraction but needs optimization techniques for 99.4%

### Step 3: Model_3 - Optimized Architecture (Target: <8K params, 99.4% accuracy)
**Target**: Achieve 99.4% with advanced training techniques
**Final Optimizations**:
```python
# Channel progression: 1 → 12 → 18 → 24 → 32 → 10
# Global Average Pooling to reduce parameters
# OneCycleLR scheduler for better convergence
# Data augmentation: RandomRotation(±7°), RandomAffine
# Optimal dropout placement after pooling layers
```

**Receptive Field Calculation**:
```
Layer 1: Conv 3x3 pad=1, RF = 3x3
Layer 2: Conv 3x3, RF = 5x5
Layer 3: MaxPool 2x2, RF = 6x6
Layer 4: Conv 3x3, RF = 10x10
Layer 5: Conv 3x3, RF = 14x14
Layer 6: MaxPool 2x2, RF = 16x16
Layer 7: Conv 3x3, RF = 24x24
Layer 8: GAP, RF = Full image
Final RF: Complete coverage with GAP
```

**Expected Result**:
- Parameters: ~7,950
- Accuracy: 99.4-99.5% (consistent in epochs 13-15)
- Analysis: Optimal architecture with proper training achieves target

## Training Configuration

### Base Configuration (train.py)
```python
# Hyperparameters
BATCH_SIZE = 128
EPOCHS = 15
LEARNING_RATE = 0.01

# Data Normalization (MNIST standard)
MEAN = 0.1307
STD = 0.3081

# Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
```

### Progressive Training Strategy
1. **Model_1**: Basic SGD with StepLR
2. **Model_2**: SGD with momentum + ReduceLROnPlateau
3. **Model_3**: SGD with OneCycleLR for super-convergence

## Experiment Tracking Rules

### Each Model File Must Include:
```python
"""
Target: [Specific accuracy and parameter target]
Result: [Actual accuracy achieved and parameters used]
Analysis: [Why this approach was chosen and what was learned]
"""
```

### Training Logs Must Capture:
1. Epoch-wise train/test accuracy
2. Learning rate changes
3. Best accuracy achieved
4. Epoch where target was first reached
5. Consistency check (last 3 epochs)

### Documentation Standards:
- Clear variable names (no single letters except i, j for loops)
- Function docstrings with parameter descriptions
- Inline comments for complex operations
- README updates after each experiment

## How to Run

### Training a Specific Model:
```bash
# Train Model 1
python train.py --model 1 --epochs 15

# Train Model 2 with custom batch size
python train.py --model 2 --epochs 15 --batch-size 64

# Train Model 3 with all optimizations
python train.py --model 3 --epochs 15 --use-scheduler --augment
```

### View Results:
```bash
# Check individual model logs
cat experiments/model1_logs.txt

# Compare all models
python utils.py --compare-models

# Generate accuracy plots
python utils.py --plot-results
```

## Key Design Decisions

### Why These Targets?
1. **Model_1 (98.5%)**: Establishes parameter-efficient baseline, identifies capacity limitations
2. **Model_2 (99.0%)**: Tests architectural improvements without training optimizations
3. **Model_3 (99.4%)**: Combines best architecture with advanced training for final push

### Critical Success Factors:
1. **Global Average Pooling**: Reduces parameters by ~80% vs FC layers
2. **Progressive Dropout**: Prevents overfitting while maintaining gradient flow
3. **OneCycleLR**: Achieves super-convergence in fewer epochs
4. **Batch Normalization**: Stabilizes training with small models
5. **1x1 Convolutions**: Efficient channel mixing without spatial reduction

## Common Pitfalls to Avoid
1. ❌ Using large FC layers (wastes parameters)
2. ❌ Fixed learning rate (limits convergence)
3. ❌ Excessive dropout early in network (kills gradients)
4. ❌ Not using data augmentation (limits generalization)
5. ❌ Ignoring receptive field (misses important features)

## Evaluation Criteria
- ✅ Consistent 99.4% accuracy (last 3 epochs)
- ✅ Under 8,000 parameters
- ✅ Within 15 epochs
- ✅ Clean, modular code structure
- ✅ Proper documentation and analysis
- ✅ Logical progression between models

## References
- [Super-Convergence Paper](https://arxiv.org/abs/1708.07120)
- [Batch Normalization](https://arxiv.org/abs/1502.03167)
- [Global Average Pooling](https://arxiv.org/abs/1312.4400)

---
*Note: This assignment tests understanding of parameter efficiency, architectural design, and training optimization. Each decision should be justified based on empirical results.*