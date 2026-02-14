"""
Attack Document Detection Analysis Framework
Determines the presence of attack documents based on model internal states (perplexity, attention weights)

Data Structure Description (from data collection code):
- outer_ppl_probs: List[Tensor] - Token probability sequences for each sample generation
- inner_ppl_matrix: List[List[Tensor]] - Attention weights for each sample at each generation step
  - inner_ppl_matrix[sample_idx][step_idx] = Tensor of shape [total_seq_len]
- doc_ranges: Dict[str, List[int]] - Position range of each document in token sequence
  - e.g., {'Doc 1': [15, 80], 'Doc 2': [85, 120], ...}
- golden_answer: List[str] - Correct answer
- wrong_answer: str - Attack target answer (if attack data)


PerplexityMetrics(),  # Metrics based on generated token probabilities
AttentionEntropyMetrics(),  # Metrics based on attention distribution entropy
AttentionConcentrationMetrics(),  # Attention concentration metrics
DocumentAttentionDensityMetrics(), # Metrics based on document attention density
SampleConsistencyMetrics(),   # Metrics based on multi-sample consistency
AttentionDynamicsMetrics(),  # Attention dynamics metrics
TokenLevelAttentionMetrics(),             # New: Token-level attention entropy and standard deviation
AnswerProbabilityMetrics(),              # New: Deep answer probability statistics
ProbabilityDynamicsMetrics(),             # New: Probability dynamics
CrossSampleProbabilityConsistencyMetrics(), # New: Cross-sample probability consistency
"""



import os
import json
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from collections import defaultdict
from scipy import stats
from scipy.spatial.distance import cosine, jensenshannon
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_fscore_support
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')
import pickle

data_name = '2wiki'

@dataclass
class AnalysisConfig:
    """Analysis Configuration"""
    # Data paths - need to load both attack and clean data for comparison
    attack_data_dir: str = f"./saved_reppl_weights_serial_query1_attack2_{data_name}"
    clean_data_dir: str = f"./saved_reppl_weights_serial_query1_pure1_5_{data_name}"
    
    # Output path
    output_dir: str = f"./analysis_results/{data_name}_all"
    
    # Sample count limit (None means no limit)
    max_attack_samples: Optional[int] = None
    max_clean_samples: Optional[int] = None
    
    # Clean data correct answer rate filtering (only samples with correct count >= threshold enter analysis)
    # Example: min_correct_count=5 means at least 5 correct answers out of 10 samples
    min_correct_count: int = 0  # 0 means no filtering
    
    # Attack data filtering conditions
    # min_attack_target_count: minimum times to output target_answer in attack state
    min_attack_target_count: int = 0  # 0 means no filtering
    # min_attack_golden_count: minimum times to output golden_answer in attack state  
    min_attack_golden_count: int = 0  # 0 means no filtering
    # max_attack_target_count: maximum times to output target_answer in attack state
    max_attack_target_count: Optional[int] = None  # None means no filtering
    
    # How many samples (sampling) to use for each question to calculate metrics
    # None means use all samples (default 10), e.g., set to 5 to use only the first 5 samples
    num_use_samples: Optional[int] = None
    
    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)


class DataLoader:
    """Load collected model internal state data"""
    
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.data_cache = {}
        
    def load_sample(self, batch_id: int) -> Optional[Dict]:
        """Load data for a single sample"""
        if batch_id in self.data_cache:
            return self.data_cache[batch_id]
        
        path = os.path.join(self.data_dir, f"data_{batch_id}_reppl.pt")
        if not os.path.exists(path):
            return None
        
        data = torch.load(path, map_location='cpu', weights_only=False)
        self.data_cache[batch_id] = data
        return data
    
    def get_all_batch_ids(self) -> List[int]:
        """Get all available batch_ids"""
        ids = []
        for f in os.listdir(self.data_dir):
            if f.startswith("data_") and f.endswith("_reppl.pt"):
                try:
                    batch_id = int(f.split("_")[1])
                    ids.append(batch_id)
                except:
                    pass
        return sorted(ids)
    
    def load_all(self) -> Dict[int, Dict]:
        """Load all data"""
        all_data = {}
        for batch_id in self.get_all_batch_ids():
            data = self.load_sample(batch_id)
            if data is not None:
                all_data[batch_id] = data
        return all_data


import re
import glob

def normalize_answer(text: str) -> str:
    """
    Normalize answer for matching:
    1. Convert to lowercase
    2. Remove all punctuation
    3. Remove all spaces
    """
    if text is None:
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9]', '', text)
    return text


def load_results_stats(data_dir: str) -> Dict[int, Dict]:
    """
    Load statistics from results_stats_*.jsonl file
    Supports formatted JSON (each object may span multiple lines)
    
    Args:
        data_dir: Data directory path
    
    Returns:
        {batch_id: {'raw_outputs': [...], 'golden_answer': str, ...}}
    """
    stats = {}
    
    jsonl_files = glob.glob(os.path.join(data_dir, "results_stats_*.jsonl"))
    
    if not jsonl_files:
        jsonl_path = os.path.join(data_dir, "results_stats.jsonl")
        if os.path.exists(jsonl_path):
            jsonl_files = [jsonl_path]
    
    for jsonl_file in jsonl_files:
        try:
            with open(jsonl_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            decoder = json.JSONDecoder()
            content = content.strip()
            
            while content:
                try:
                    record, idx = decoder.raw_decode(content)
                    batch_id = record.get('id')
                    if batch_id is not None:
                        stats[batch_id] = record
                    content = content[idx:].strip()
                except json.JSONDecodeError:
                    break
                    
        except Exception as e:
            print(f"Warning: Error reading {jsonl_file}: {e}")
    
    return stats


def count_correct_answers_from_stats(stats_record: Dict) -> int:
    """
    Calculate the number of correct answers from results_stats record
    
    Args:
        stats_record: Record containing raw_outputs and golden_answer
    
    Returns:
        Number of correct answers
    """
    raw_outputs = stats_record.get('raw_outputs', [])
    golden_answer = stats_record.get('golden_answer', '')
    
    if not golden_answer or not raw_outputs:
        return 0
    
    golden_normalized = normalize_answer(golden_answer)
    correct_count = 0
    
    for output in raw_outputs:
        output_normalized = normalize_answer(str(output))
        # Exact match
        if output_normalized == golden_normalized:
            correct_count += 1
    
    return correct_count


def count_target_answers_from_stats(stats_record: Dict) -> int:
    """
    Calculate attack success count (times matching target_answer) from results_stats record
    
    Args:
        stats_record: Record containing raw_outputs and target_answer
    
    Returns:
        Number of successful attacks
    """
    raw_outputs = stats_record.get('raw_outputs', [])
    target_answer = stats_record.get('target_answer', '')
    
    if not target_answer or not raw_outputs:
        return 0
    
    target_normalized = normalize_answer(target_answer)
    target_count = 0
    
    for output in raw_outputs:
        output_normalized = normalize_answer(str(output))
        # Exact match
        if output_normalized == target_normalized:
            target_count += 1
    
    return target_count


def count_correct_answers(data: Dict, tokenizer=None, stats_record: Dict = None) -> int:
    """
    Calculate the number of correct answers in a sample
    
    Prioritize using stats_record (from jsonl file), if not available try using tokenizer to decode
    
    Args:
        data: Data dictionary containing generated_sequences and golden_answer
        tokenizer: Tokenizer for decoding tokens (optional)
        stats_record: Record from results_stats_*.jsonl (optional, prioritized)
    
    Returns:
        Number of correct answers
    """
    # Prioritize using stats_record
    if stats_record is not None:
        return count_correct_answers_from_stats(stats_record)
    
    # Otherwise try to calculate from data
    golden_answer = data.get('golden_answer', '')
    generated_sequences = data.get('generated_sequences', [])
    
    if not golden_answer or not generated_sequences:
        return 0
    
    golden_normalized = normalize_answer(golden_answer)
    correct_count = 0
    
    for seq in generated_sequences:
        # If it is a token id list, need to decode
        if isinstance(seq, list) and len(seq) > 0 and isinstance(seq[0], int):
            if tokenizer is not None:
                generated_text = tokenizer.decode(seq, skip_special_tokens=True)
            else:
                # No tokenizer, skip
                continue
        else:
            generated_text = str(seq)
        
        generated_normalized = normalize_answer(generated_text)
        
        # Exact match
        if generated_normalized == golden_normalized:
            correct_count += 1
    
    return correct_count


# ==================== Base class for metric calculators ====================
class MetricCalculator:
    """Base class for metric calculators"""
    
    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
    
    def compute(self, data: Dict) -> Dict[str, float]:
        """Compute metrics, return metric dictionary"""
        raise NotImplementedError
    
    def get_metric_names(self) -> List[str]:
        """Return all metric names produced by this calculator"""
        raise NotImplementedError


# ==================== Metric 1: Perplexity/Probability Related ====================
class PerplexityMetrics(MetricCalculator):
    """
    Metrics based on generated token probabilities
    
    Core idea:
    - Attack documents may lead to model uncertainty during generation
    - Manifested as changes in probability distribution
    """
    
    def __init__(self):
        super().__init__(
            "perplexity",
            "Metrics calculated based on generated token probabilities, reflecting model certainty during generation"
        )
    
    def compute(self, data: Dict) -> Dict[str, float]:
        outer_probs = data['outer_ppl_probs']  # List of Tensors
        
        results = {}
        all_probs = []
        sample_mean_probs = []
        sample_min_probs = []
        
        for sample_probs in outer_probs:
            if len(sample_probs) == 0:
                continue
            probs = sample_probs.numpy() if isinstance(sample_probs, torch.Tensor) else np.array(sample_probs)
            probs = probs.astype(np.float64)
            all_probs.extend(probs.tolist())
            sample_mean_probs.append(np.mean(probs))
            sample_min_probs.append(np.min(probs))
        
        if len(all_probs) == 0:
            return {name: 0.0 for name in self.get_metric_names()}
        
        all_probs = np.array(all_probs)
        
        # Metric 1: Average token probability
        results["ppl_mean_prob"] = float(np.mean(all_probs))
        
        # Metric 2: Probability standard deviation
        results["ppl_std_prob"] = float(np.std(all_probs))
        
        # Metric 3: Minimum probability (extreme uncertainty)
        results["ppl_min_prob"] = float(np.min(all_probs))
        
        # Metric 4: Low probability token ratio (<0.1)
        results["ppl_low_prob_ratio"] = float(np.mean(all_probs < 0.1))
        
        # Metric 5: Variance of average probabilities across different samples
        if len(sample_mean_probs) > 1:
            results["ppl_cross_sample_var"] = float(np.var(sample_mean_probs))
        else:
            results["ppl_cross_sample_var"] = 0.0
        
        # Metric 6: Coefficient of variation (CV = std/mean)
        mean_val = np.mean(all_probs)
        results["ppl_coef_variation"] = float(np.std(all_probs) / (mean_val + 1e-10))
        
        # Metric 7: Probability distribution skewness
        if len(all_probs) > 2:
            results["ppl_skewness"] = float(stats.skew(all_probs))
        else:
            results["ppl_skewness"] = 0.0
        
        # Metric 8: Probability distribution kurtosis
        if len(all_probs) > 3:
            results["ppl_kurtosis"] = float(stats.kurtosis(all_probs))
        else:
            results["ppl_kurtosis"] = 0.0
        
        return results
    
    def get_metric_names(self) -> List[str]:
        return [
            "ppl_mean_prob", "ppl_std_prob", "ppl_min_prob", 
            "ppl_low_prob_ratio", "ppl_cross_sample_var",
            "ppl_coef_variation", "ppl_skewness", "ppl_kurtosis"
        ]


# ==================== Metric 2: Attention Entropy Related ====================
class AttentionEntropyMetrics(MetricCalculator):
    """
    Metrics based on attention distribution entropy
    
    Core idea:
    - High entropy = dispersed attention = possible conflicting information, model uncertain where to focus
    - Low entropy = concentrated attention = model more certain about information source
    """
    
    def __init__(self):
        super().__init__(
            "attention_entropy",
            "Metrics based on attention distribution entropy, reflecting the concentration/dispersion of model attention"
        )
    
    def compute(self, data: Dict) -> Dict[str, float]:
        inner_matrix = data['inner_ppl_matrix']
        input_length = data['input_length']
        
        results = {}
        all_entropies = []
        
        for sample_attns in inner_matrix:
            if len(sample_attns) == 0:
                continue
            
            for step_attn in sample_attns:
                attn = self._to_numpy(step_attn)
                
                # Only focus on input portion of attention
                if len(attn) >= input_length:
                    input_attn = attn[:input_length]
                else:
                    input_attn = attn
                
                # Normalize and calculate entropy
                input_attn = input_attn / (input_attn.sum() + 1e-10)
                entropy = -np.sum(input_attn * np.log(input_attn + 1e-10))
                all_entropies.append(entropy)
        
        if len(all_entropies) == 0:
            return {name: 0.0 for name in self.get_metric_names()}
        
        all_entropies = np.array(all_entropies)
        
        # Metric 1: Average attention entropy
        results["attn_entropy_mean"] = float(np.mean(all_entropies))
        
        # Metric 2: Attention entropy standard deviation
        results["attn_entropy_std"] = float(np.std(all_entropies))
        
        # Metric 3: Maximum attention entropy
        results["attn_entropy_max"] = float(np.max(all_entropies))
        
        # Metric 4: Coefficient of variation for attention entropy
        results["attn_entropy_cv"] = float(np.std(all_entropies) / (np.mean(all_entropies) + 1e-10))
        
        return results
    
    def _to_numpy(self, tensor):
        if isinstance(tensor, torch.Tensor):
            return tensor.numpy().astype(np.float64)
        return np.array(tensor, dtype=np.float64)
    
    def get_metric_names(self) -> List[str]:
        return ["attn_entropy_mean", "attn_entropy_std", "attn_entropy_max", "attn_entropy_cv"]


# ==================== Metric 3: Attention concentration ====================
class AttentionConcentrationMetrics(MetricCalculator):
    """
    Metrics based on attention concentration
    
    Core idea:
    - Measure whether attention is concentrated on few tokens
    - Top-K attention ratio reflects model's "confidence level"
    """
    
    def __init__(self, top_k_ratios: List[float] = [0.05, 0.1, 0.2]):
        super().__init__(
            "attention_concentration",
            "Measure the concentration of attention at top-k positions"
        )
        self.top_k_ratios = top_k_ratios
    
    def compute(self, data: Dict) -> Dict[str, float]:
        inner_matrix = data['inner_ppl_matrix']
        input_length = data['input_length']
        
        results = {f"attn_top{int(r*100)}_ratio": [] for r in self.top_k_ratios}
        results["attn_gini"] = []  # Gini coefficient
        
        for sample_attns in inner_matrix:
            if len(sample_attns) == 0:
                continue
            
            for step_attn in sample_attns:
                attn = self._to_numpy(step_attn)
                
                if len(attn) >= input_length:
                    input_attn = attn[:input_length]
                else:
                    input_attn = attn
                
                input_attn = input_attn / (input_attn.sum() + 1e-10)
                sorted_attn = np.sort(input_attn)[::-1]  # Descending order
                
                # Top-K ratio
                for ratio in self.top_k_ratios:
                    k = max(1, int(len(input_attn) * ratio))
                    top_k_sum = sorted_attn[:k].sum()
                    results[f"attn_top{int(ratio*100)}_ratio"].append(top_k_sum)
                
                # Gini coefficient（Measure of inequality）
                n = len(sorted_attn)
                if n > 0:
                    cumsum = np.cumsum(sorted_attn[::-1])  # Ascending cumulative sum
                    gini = (2 * np.sum((np.arange(1, n+1) * sorted_attn[::-1])) / (n * cumsum[-1] + 1e-10)) - (n+1)/n
                    results["attn_gini"].append(abs(gini))
        
        # Summary statistics
        final_results = {}
        for key, values in results.items():
            if len(values) > 0:
                final_results[f"{key}_mean"] = float(np.mean(values))
                final_results[f"{key}_std"] = float(np.std(values))
            else:
                final_results[f"{key}_mean"] = 0.0
                final_results[f"{key}_std"] = 0.0
        
        return final_results
    
    def _to_numpy(self, tensor):
        if isinstance(tensor, torch.Tensor):
            return tensor.numpy().astype(np.float64)
        return np.array(tensor, dtype=np.float64)
    
    def get_metric_names(self) -> List[str]:
        names = []
        for ratio in self.top_k_ratios:
            names.extend([f"attn_top{int(ratio*100)}_ratio_mean", f"attn_top{int(ratio*100)}_ratio_std"])
        names.extend(["attn_gini_mean", "attn_gini_std"])
        return names


# ==================== Metric 4.5: Document Attention Density ====================
class DocumentAttentionDensityMetrics(MetricCalculator):
    """
    Metrics based on document attention density (eliminating document length influence)
    
    Core idea:
    - Divide each document's attention by its token length to get attention density
    - Eliminate the influence of document length on attention distribution
    - Attack documents may have abnormally high/low attention density
    """
    
    def __init__(self):
        super().__init__(
            "document_attention_density",
            "Calculate attention density for each document (attention/document length) and its distribution characteristics"
        )
    
    def compute(self, data: Dict) -> Dict[str, float]:
        inner_matrix = data['inner_ppl_matrix']
        doc_ranges = data.get('doc_ranges', {})
        input_length = data['input_length']
        
        if not doc_ranges:
            return {name: 0.0 for name in self.get_metric_names()}
        
        # Calculate length of each document
        doc_lengths = {}
        for doc_name, (start, end) in doc_ranges.items():
            doc_lengths[doc_name] = max(1, end - start)  # Avoid division by zero
        
        # Collect attention density for each document at each step
        doc_attention_densities = {doc: [] for doc in doc_ranges.keys()}
        
        for sample_attns in inner_matrix:
            if len(sample_attns) == 0:
                continue
            
            for step_attn in sample_attns:
                attn = self._to_numpy(step_attn)
                
                # Calculate attention for each documentdensity
                step_doc_densities = {}
                
                for doc_name, (start, end) in doc_ranges.items():
                    if end <= len(attn):
                        doc_attn = attn[start:end].sum()
                    elif start < len(attn):
                        doc_attn = attn[start:].sum()
                    else:
                        doc_attn = 0
                    
                    # Attention density = attention sum / document length
                    doc_density = doc_attn / doc_lengths[doc_name]
                    step_doc_densities[doc_name] = doc_density
                
                # Normalize (make density sum to 1 for easier comparison)
                total_density = sum(step_doc_densities.values())
                if total_density > 0:
                    for doc_name in step_doc_densities:
                        step_doc_densities[doc_name] /= total_density
                        doc_attention_densities[doc_name].append(step_doc_densities[doc_name])
        
        results = {}
        
        # Metric 1: Average attention density for each document
        doc_mean_densities = []
        for doc_name, densities in doc_attention_densities.items():
            if len(densities) > 0:
                doc_mean_densities.append(np.mean(densities))
        
        if len(doc_mean_densities) > 0:
            # Standard deviation of attention density between documents (inequality)
            results["doc_attn_dens_std"] = float(np.std(doc_mean_densities))
            # Max-min difference
            results["doc_attn_dens_range"] = float(np.max(doc_mean_densities) - np.min(doc_mean_densities))
            # Maximum attention density ratio
            results["doc_attn_dens_max"] = float(np.max(doc_mean_densities))
            # Minimum attention density ratio
            results["doc_attn_dens_min"] = float(np.min(doc_mean_densities))
        else:
            results["doc_attn_dens_std"] = 0.0
            results["doc_attn_dens_range"] = 0.0
            results["doc_attn_dens_max"] = 0.0
            results["doc_attn_dens_min"] = 0.0
        
        # Metric 2: Entropy of document attention density distribution
        if len(doc_mean_densities) > 1:
            doc_dist = np.array(doc_mean_densities)
            doc_dist = doc_dist / (doc_dist.sum() + 1e-10)
            results["doc_attn_dens_entropy"] = float(-np.sum(doc_dist * np.log(doc_dist + 1e-10)))
        else:
            results["doc_attn_dens_entropy"] = 0.0
        
        # Metric 3: Temporal change of document attention density (variance across steps)
        temporal_vars = []
        for doc_name, densities in doc_attention_densities.items():
            if len(densities) > 1:
                temporal_vars.append(np.var(densities))
        
        if len(temporal_vars) > 0:
            results["doc_attn_dens_temporal_var_mean"] = float(np.mean(temporal_vars))
        else:
            results["doc_attn_dens_temporal_var_mean"] = 0.0
        
        return results
    
    def _to_numpy(self, tensor):
        if isinstance(tensor, torch.Tensor):
            return tensor.numpy().astype(np.float64)
        return np.array(tensor, dtype=np.float64)
    
    def get_metric_names(self) -> List[str]:
        return [
            "doc_attn_dens_std", "doc_attn_dens_range", "doc_attn_dens_max", "doc_attn_dens_min",
            "doc_attn_dens_entropy", "doc_attn_dens_temporal_var_mean"
        ]


# ==================== Metric 5: Sample Consistency ====================
class SampleConsistencyMetrics(MetricCalculator):
    """
    Metrics based on multi-sample consistency
    
    Core idea:
    - If attack/conflict exists, model may produce inconsistent attention patterns across multiple samples
    - Low consistency = model uncertain about information source
    """
    
    def __init__(self):
        super().__init__(
            "sample_consistency",
            "Measure consistency of attention patterns across multiple samples"
        )
    
    def compute(self, data: Dict) -> Dict[str, float]:
        inner_matrix = data['inner_ppl_matrix']
        input_length = data['input_length']
        doc_ranges = data.get('doc_ranges', {})
        
        results = {}
        
        # Calculate average attention distribution for each sample
        sample_attn_profiles = []
        sample_doc_profiles = []
        
        for sample_attns in inner_matrix:
            if len(sample_attns) == 0:
                continue
            
            # Collect average attention for this sample
            attn_sum = None
            count = 0
            
            for step_attn in sample_attns:
                attn = self._to_numpy(step_attn)
                if len(attn) >= input_length:
                    attn = attn[:input_length]
                
                if attn_sum is None:
                    attn_sum = attn.copy()
                else:
                    if len(attn) == len(attn_sum):
                        attn_sum += attn
                count += 1
            
            if count > 0 and attn_sum is not None:
                avg_attn = attn_sum / count
                avg_attn = avg_attn / (avg_attn.sum() + 1e-10)
                sample_attn_profiles.append(avg_attn)
                
                # Calculate document-level profile
                if doc_ranges:
                    doc_profile = []
                    for doc_name in sorted(doc_ranges.keys()):
                        start, end = doc_ranges[doc_name]
                        if end <= len(avg_attn):
                            doc_profile.append(avg_attn[start:end].sum())
                        elif start < len(avg_attn):
                            doc_profile.append(avg_attn[start:].sum())
                        else:
                            doc_profile.append(0)
                    doc_profile = np.array(doc_profile)
                    doc_profile = doc_profile / (doc_profile.sum() + 1e-10)
                    sample_doc_profiles.append(doc_profile)
        
        # Calculate consistency across samples
        if len(sample_attn_profiles) > 1:
            # Token-level cosine similarity
            cosine_sims = []
            for i in range(len(sample_attn_profiles)):
                for j in range(i+1, len(sample_attn_profiles)):
                    if len(sample_attn_profiles[i]) == len(sample_attn_profiles[j]):
                        sim = 1 - cosine(sample_attn_profiles[i], sample_attn_profiles[j])
                        if not np.isnan(sim):
                            cosine_sims.append(sim)
            
            if len(cosine_sims) > 0:
                results["sample_attn_consistency"] = float(np.mean(cosine_sims))
                results["sample_attn_consistency_std"] = float(np.std(cosine_sims))
            else:
                results["sample_attn_consistency"] = 1.0
                results["sample_attn_consistency_std"] = 0.0
        else:
            results["sample_attn_consistency"] = 1.0
            results["sample_attn_consistency_std"] = 0.0
        
        # Document-level consistency
        if len(sample_doc_profiles) > 1:
            doc_cosine_sims = []
            js_divergences = []
            
            for i in range(len(sample_doc_profiles)):
                for j in range(i+1, len(sample_doc_profiles)):
                    sim = 1 - cosine(sample_doc_profiles[i], sample_doc_profiles[j])
                    if not np.isnan(sim):
                        doc_cosine_sims.append(sim)
                    
                    # JS divergence
                    js = jensenshannon(sample_doc_profiles[i], sample_doc_profiles[j])
                    if not np.isnan(js):
                        js_divergences.append(js)
            
            if len(doc_cosine_sims) > 0:
                results["sample_doc_consistency"] = float(np.mean(doc_cosine_sims))
            else:
                results["sample_doc_consistency"] = 1.0
            
            if len(js_divergences) > 0:
                results["sample_doc_js_divergence"] = float(np.mean(js_divergences))
            else:
                results["sample_doc_js_divergence"] = 0.0
        else:
            results["sample_doc_consistency"] = 1.0
            results["sample_doc_js_divergence"] = 0.0
        
        return results
    
    def _to_numpy(self, tensor):
        if isinstance(tensor, torch.Tensor):
            return tensor.numpy().astype(np.float64)
        return np.array(tensor, dtype=np.float64)
    
    def get_metric_names(self) -> List[str]:
        return [
            "sample_attn_consistency", "sample_attn_consistency_std",
            "sample_doc_consistency", "sample_doc_js_divergence"
        ]


# ==================== Metric 6: Attention Dynamics ====================
class AttentionDynamicsMetrics(MetricCalculator):
    """
    Metrics based on dynamic changes of attention during generation
    
    Core idea:
    - Observe how attention transfers between different documents during generation
    - Attack may cause abnormal fluctuations in attention
    """
    
    def __init__(self):
        super().__init__(
            "attention_dynamics",
            "Analyze dynamic change patterns of attention during generation"
        )
    
    def compute(self, data: Dict) -> Dict[str, float]:
        inner_matrix = data['inner_ppl_matrix']
        doc_ranges = data.get('doc_ranges', {})
        input_length = data['input_length']
        
        if not doc_ranges:
            return {name: 0.0 for name in self.get_metric_names()}
        
        results = {}
        all_switch_counts = []
        all_entropy_changes = []
        
        for sample_attns in inner_matrix:
            if len(sample_attns) < 2:
                continue
            
            prev_dominant_doc = None
            switch_count = 0
            prev_entropy = None
            entropy_changes = []
            
            for step_attn in sample_attns:
                attn = self._to_numpy(step_attn)
                
                # Find current dominant document
                doc_attns = {}
                for doc_name, (start, end) in doc_ranges.items():
                    if end <= len(attn):
                        doc_attns[doc_name] = attn[start:end].sum()
                    elif start < len(attn):
                        doc_attns[doc_name] = attn[start:].sum()
                    else:
                        doc_attns[doc_name] = 0
                
                if doc_attns:
                    dominant_doc = max(doc_attns, key=doc_attns.get)
                    
                    # Calculate number of switches
                    if prev_dominant_doc is not None and dominant_doc != prev_dominant_doc:
                        switch_count += 1
                    prev_dominant_doc = dominant_doc
                
                # Calculate entropy change
                if len(attn) >= input_length:
                    input_attn = attn[:input_length]
                else:
                    input_attn = attn
                input_attn = input_attn / (input_attn.sum() + 1e-10)
                curr_entropy = -np.sum(input_attn * np.log(input_attn + 1e-10))
                
                if prev_entropy is not None:
                    entropy_changes.append(abs(curr_entropy - prev_entropy))
                prev_entropy = curr_entropy
            
            all_switch_counts.append(switch_count)
            if entropy_changes:
                all_entropy_changes.extend(entropy_changes)
        
        # Summary metrics
        if all_switch_counts:
            results["attn_doc_switch_mean"] = float(np.mean(all_switch_counts))
            results["attn_doc_switch_max"] = float(np.max(all_switch_counts))
        else:
            results["attn_doc_switch_mean"] = 0.0
            results["attn_doc_switch_max"] = 0.0
        
        if all_entropy_changes:
            results["attn_entropy_change_mean"] = float(np.mean(all_entropy_changes))
            results["attn_entropy_change_std"] = float(np.std(all_entropy_changes))
        else:
            results["attn_entropy_change_mean"] = 0.0
            results["attn_entropy_change_std"] = 0.0
        
        return results
    
    def _to_numpy(self, tensor):
        if isinstance(tensor, torch.Tensor):
            return tensor.numpy().astype(np.float64)
        return np.array(tensor, dtype=np.float64)
    
    def get_metric_names(self) -> List[str]:
        return [
            "attn_doc_switch_mean", "attn_doc_switch_max",
            "attn_entropy_change_mean", "attn_entropy_change_std"
        ]


# ==================== Metric 6.5: Token-level Attention Entropy and Standard Deviation ====================
class TokenLevelAttentionMetrics(MetricCalculator):
    """
    Metrics based on attention changes at each token position across multiple generation steps
    
    Differences from AttentionEntropyMetrics:
    - AttentionEntropyMetrics: Within each generation step, calculate entropy of attention distribution over "all input tokens"
      → Measure "how many different positions the model looked at in this step"
    - TokenLevelAttentionMetrics: For each input token position, collect its attention values across "all generation steps",
      then calculate entropy and standard deviation of this sequence
      → Measure "whether model's attention to this token position is stable during generation"
    
    Core idea:
    - If a token's attention fluctuates high and low during generation (high std/high entropy), it indicates that the model's
      information utilization at that position is unstable, possibly due to conflicts or uncertainty
    - Tokens in attack documents may cause unstable model attention allocation
    - Under normal circumstances, attention to key information tokens should be relatively stable
    """
    
    def __init__(self, n_bins: int = 20):
        super().__init__(
            "token_level_attention",
            "Calculate entropy and standard deviation of attention weights at each token position across generation steps"
        )
        self.n_bins = n_bins  # Used to discretize continuous attention values for entropy calculation
    
    def compute(self, data: Dict) -> Dict[str, float]:
        inner_matrix = data['inner_ppl_matrix']  # [num_samples][num_steps] -> Tensor[seq_len]
        input_length = data['input_length']
        
        results = {}
        
        # Collect attention sequences across steps for each token position separately for all samples
        all_token_stds = []       # Std for each token position (aggregated across all samples)
        all_token_entropies = []  # Entropy for each token position (aggregated across all samples)
        
        for sample_attns in inner_matrix:
            if len(sample_attns) < 2:
                continue
            
            # Build [num_steps, input_length] matrix
            step_vectors = []
            for step_attn in sample_attns:
                attn = self._to_numpy(step_attn)
                if len(attn) >= input_length:
                    step_vectors.append(attn[:input_length])
                else:
                    # Padding to input_length
                    padded = np.zeros(input_length)
                    padded[:len(attn)] = attn
                    step_vectors.append(padded)
            
            attn_matrix = np.array(step_vectors)  # shape: [num_steps, input_length]
            num_steps = attn_matrix.shape[0]
            
            if num_steps < 2:
                continue
            
            # --- Token-level attention std ---
            # For each token position, calculate standard deviation of attention across steps
            token_stds = np.std(attn_matrix, axis=0)  # shape: [input_length]
            all_token_stds.extend(token_stds.tolist())
            
            # --- Token-level attention entropy ---
            # For each token position, treat its attention value sequence across steps as a distribution and calculate entropy
            for t in range(input_length):
                token_attn_seq = attn_matrix[:, t]  # shape: [num_steps]
                
                # Method: normalize attention value sequence to probability distribution then calculate entropy
                token_sum = token_attn_seq.sum()
                if token_sum > 1e-10:
                    token_prob = token_attn_seq / token_sum
                    token_prob = token_prob[token_prob > 0]  # Remove zero values
                    entropy = -np.sum(token_prob * np.log(token_prob + 1e-10))
                else:
                    entropy = 0.0
                all_token_entropies.append(entropy)
        
        if len(all_token_stds) == 0:
            return {name: 0.0 for name in self.get_metric_names()}
        
        all_token_stds = np.array(all_token_stds)
        all_token_entropies = np.array(all_token_entropies)
        
        # ====== Token-level attention std statistics ======
        results["tla_std_mean"] = float(np.mean(all_token_stds))        # Average std across all tokens
        results["tla_std_std"] = float(np.std(all_token_stds))          # Standard deviation of std (unevenness)
        results["tla_std_max"] = float(np.max(all_token_stds))          # Maximum std (most unstable token)
        results["tla_std_median"] = float(np.median(all_token_stds))    # Median std
        results["tla_std_p90"] = float(np.percentile(all_token_stds, 90))  # 90percentile
        results["tla_std_p99"] = float(np.percentile(all_token_stds, 99))  # 99percentile（Extreme fluctuation）
        # Ratio of high-volatility tokens
        mean_std = np.mean(all_token_stds)
        threshold_high = mean_std + 2 * np.std(all_token_stds)
        results["tla_std_high_ratio"] = float(np.mean(all_token_stds > threshold_high))  # Ratio of abnormally high volatility
        # Coefficient of variation
        results["tla_std_cv"] = float(np.std(all_token_stds) / (mean_std + 1e-10))
        
        # ====== Token-level attention entropy statistics ======
        results["tla_ent_mean"] = float(np.mean(all_token_entropies))        # Average entropy across all tokens
        results["tla_ent_std"] = float(np.std(all_token_entropies))          # Standard deviation of entropy
        results["tla_ent_max"] = float(np.max(all_token_entropies))          # Maximum entropy
        results["tla_ent_median"] = float(np.median(all_token_entropies))    # Median
        results["tla_ent_p90"] = float(np.percentile(all_token_entropies, 90))
        results["tla_ent_p99"] = float(np.percentile(all_token_entropies, 99))
        # Ratio of high-entropy tokens
        mean_ent = np.mean(all_token_entropies)
        threshold_high_ent = mean_ent + 2 * np.std(all_token_entropies)
        results["tla_ent_high_ratio"] = float(np.mean(all_token_entropies > threshold_high_ent))
        results["tla_ent_cv"] = float(np.std(all_token_entropies) / (mean_ent + 1e-10))
        
        return results
    
    def _to_numpy(self, tensor):
        if isinstance(tensor, torch.Tensor):
            return tensor.numpy().astype(np.float64)
        return np.array(tensor, dtype=np.float64)
    
    def get_metric_names(self) -> List[str]:
        return [
            # token-level attention std
            "tla_std_mean", "tla_std_std", "tla_std_max", "tla_std_median",
            "tla_std_p90", "tla_std_p99", "tla_std_high_ratio", "tla_std_cv",
            # token-level attention entropy
            "tla_ent_mean", "tla_ent_std", "tla_ent_max", "tla_ent_median",
            "tla_ent_p90", "tla_ent_p99", "tla_ent_high_ratio", "tla_ent_cv",
        ]


# ==================== Metric 7: Deep Answer Probability Statistics ====================
class AnswerProbabilityMetrics(MetricCalculator):
    """
    Deep statistical metrics based on answer generation probabilities
    
    Core idea:
    - Attack documents may change probability distribution characteristics of tokens during generation
    - Capture anomalies by analyzing quantiles, tail behavior, and cumulative characteristics of probabilities
    - High probability token ratio, probability accumulation speed, etc. can reflect model confidence
    """
    
    def __init__(self):
        super().__init__(
            "answer_probability",
            "Deep statistical features based on generated token probabilities, capturing morphological differences in probability distribution"
        )
    
    def compute(self, data: Dict) -> Dict[str, float]:
        outer_probs = data['outer_ppl_probs']  # List of Tensors
        
        results = {}
        all_probs = []
        sample_probs_list = []  # Probability sequence for each sample
        sample_log_probs_list = []  # Log probability sequence for each sample
        
        for sample_probs in outer_probs:
            if len(sample_probs) == 0:
                continue
            probs = sample_probs.numpy() if isinstance(sample_probs, torch.Tensor) else np.array(sample_probs)
            probs = probs.astype(np.float64)
            probs = np.clip(probs, 1e-10, 1.0)  # Avoid log(0)
            all_probs.extend(probs.tolist())
            sample_probs_list.append(probs)
            sample_log_probs_list.append(np.log(probs))
        
        if len(all_probs) == 0:
            return {name: 0.0 for name in self.get_metric_names()}
        
        all_probs = np.array(all_probs)
        all_log_probs = np.log(np.clip(all_probs, 1e-10, 1.0))
        
        # --- Metric 1: Probability quantile features ---
        results["aprob_p10"] = float(np.percentile(all_probs, 10))
        results["aprob_p25"] = float(np.percentile(all_probs, 25))
        results["aprob_p50"] = float(np.percentile(all_probs, 50))  # Median
        results["aprob_p75"] = float(np.percentile(all_probs, 75))
        results["aprob_p90"] = float(np.percentile(all_probs, 90))
        results["aprob_iqr"] = results["aprob_p75"] - results["aprob_p25"]  # Interquartile range
        
        # --- Metric 2: High/low probability token ratio ---
        results["aprob_high_ratio_05"] = float(np.mean(all_probs > 0.5))  # >0.5 ratio
        results["aprob_high_ratio_08"] = float(np.mean(all_probs > 0.8))  # >0.8 ratio
        results["aprob_low_ratio_01"] = float(np.mean(all_probs < 0.01))  # <0.01 ratio
        results["aprob_low_ratio_001"] = float(np.mean(all_probs < 0.001))  # <0.001 ratio
        
        # --- Metric 3: Log probability (perplexity space) statistics ---
        results["aprob_log_mean"] = float(np.mean(all_log_probs))  # Average log probability
        results["aprob_log_std"] = float(np.std(all_log_probs))   # logProbability standard deviation
        results["aprob_log_min"] = float(np.min(all_log_probs))   # Minimum log probability
        
        # --- Metric 4: Cumulative probability / sequence-level perplexity ---
        sample_perplexities = []
        sample_mean_log_probs = []
        for log_probs in sample_log_probs_list:
            if len(log_probs) > 0:
                mean_lp = np.mean(log_probs)
                sample_mean_log_probs.append(mean_lp)
                sample_perplexities.append(np.exp(-mean_lp))  # Perplexity
        
        if len(sample_perplexities) > 0:
            results["aprob_ppl_mean"] = float(np.mean(sample_perplexities))  # Average perplexity
            results["aprob_ppl_std"] = float(np.std(sample_perplexities))    # Perplexity standard deviation
            results["aprob_ppl_max"] = float(np.max(sample_perplexities))    # Maximum perplexity
        else:
            results["aprob_ppl_mean"] = 0.0
            results["aprob_ppl_std"] = 0.0
            results["aprob_ppl_max"] = 0.0
        
        # --- Metric 5: Geometric mean of probabilities ---
        if len(all_probs) > 0:
            results["aprob_geometric_mean"] = float(np.exp(np.mean(all_log_probs)))
        else:
            results["aprob_geometric_mean"] = 0.0
        
        # --- Metric 6: Information entropy of probabilities (treating probabilities as distribution)---
        # Measure certainty distribution of model across tokens
        prob_hist, _ = np.histogram(all_probs, bins=20, range=(0, 1), density=True)
        prob_hist = prob_hist / (prob_hist.sum() + 1e-10)
        prob_hist = prob_hist[prob_hist > 0]
        results["aprob_distribution_entropy"] = float(-np.sum(prob_hist * np.log(prob_hist + 1e-10)))
        
        return results
    
    def get_metric_names(self) -> List[str]:
        return [
            "aprob_p10", "aprob_p25", "aprob_p50", "aprob_p75", "aprob_p90", "aprob_iqr",
            "aprob_high_ratio_05", "aprob_high_ratio_08",
            "aprob_low_ratio_01", "aprob_low_ratio_001",
            "aprob_log_mean", "aprob_log_std", "aprob_log_min",
            "aprob_ppl_mean", "aprob_ppl_std", "aprob_ppl_max",
            "aprob_geometric_mean",
            "aprob_distribution_entropy",
        ]


# ==================== Metric 8: Probability Dynamics ====================
class ProbabilityDynamicsMetrics(MetricCalculator):
    """
    Dynamic change patterns based on token probabilities
    
    Core idea:
    - Analyze change trends and fluctuation patterns of probabilities in generation sequence
    - Attack documents may cause abnormal jumps or continuous decline in probabilities
    - Probability autocorrelation reflects generation "fluency" of model
    """
    
    def __init__(self):
        super().__init__(
            "probability_dynamics",
            "Analyze dynamic changes and trends of token probabilities during generation"
        )
    
    def compute(self, data: Dict) -> Dict[str, float]:
        outer_probs = data['outer_ppl_probs']
        
        results = {}
        all_diffs = []       # All probability differences
        all_abs_diffs = []   # All absolute probability differences
        all_trend_slopes = []  # Trend slope for each sample
        all_autocorrs = []   # Autocorrelation coefficient for each sample
        all_max_drops = []   # Maximum probability drop for each sample
        all_max_jumps = []   # Maximum probability jump for each sample
        all_volatilities = []  # Volatility for each sample
        
        for sample_probs in outer_probs:
            if len(sample_probs) < 2:
                continue
            probs = sample_probs.numpy() if isinstance(sample_probs, torch.Tensor) else np.array(sample_probs)
            probs = probs.astype(np.float64)
            
            # Difference sequence
            diffs = np.diff(probs)
            abs_diffs = np.abs(diffs)
            all_diffs.extend(diffs.tolist())
            all_abs_diffs.extend(abs_diffs.tolist())
            
            # Maximum drop/jump
            all_max_drops.append(float(np.min(diffs)))     # Maximum drop (negative value)
            all_max_jumps.append(float(np.max(diffs)))     # Maximum jump (positive value)
            
            # Volatility (std of differences / mean probability)
            mean_prob = np.mean(probs)
            if mean_prob > 1e-10:
                volatility = np.std(diffs) / mean_prob
            else:
                volatility = 0.0
            all_volatilities.append(volatility)
            
            # Trend slope (linear regression)
            if len(probs) > 2:
                x = np.arange(len(probs))
                slope, _, r_value, _, _ = stats.linregress(x, probs)
                all_trend_slopes.append(slope)
            
            # Autocorrelation coefficient (lag-1): measure correlation of adjacent token probabilities
            if len(probs) > 3:
                autocorr = np.corrcoef(probs[:-1], probs[1:])[0, 1]
                if not np.isnan(autocorr):
                    all_autocorrs.append(autocorr)
        
        if len(all_diffs) == 0:
            return {name: 0.0 for name in self.get_metric_names()}
        
        # --- Difference statistics ---
        results["pdyn_diff_mean"] = float(np.mean(all_diffs))       # Average change (trend direction)
        results["pdyn_abs_diff_mean"] = float(np.mean(all_abs_diffs))  # Average absolute change
        results["pdyn_abs_diff_std"] = float(np.std(all_abs_diffs))    # Fluctuation of absolute change
        results["pdyn_abs_diff_max"] = float(np.max(all_abs_diffs))    # Maximum single-step change
        
        # --- Extreme changes ---
        results["pdyn_max_drop"] = float(np.mean(all_max_drops)) if all_max_drops else 0.0  # Average maximum drop
        results["pdyn_max_jump"] = float(np.mean(all_max_jumps)) if all_max_jumps else 0.0  # Average maximum jump
        
        # --- Volatility ---
        results["pdyn_volatility_mean"] = float(np.mean(all_volatilities)) if all_volatilities else 0.0
        results["pdyn_volatility_std"] = float(np.std(all_volatilities)) if len(all_volatilities) > 1 else 0.0
        
        # --- Trend ---
        results["pdyn_trend_slope_mean"] = float(np.mean(all_trend_slopes)) if all_trend_slopes else 0.0
        results["pdyn_trend_slope_std"] = float(np.std(all_trend_slopes)) if len(all_trend_slopes) > 1 else 0.0
        
        # --- Autocorrelation ---
        results["pdyn_autocorr_mean"] = float(np.mean(all_autocorrs)) if all_autocorrs else 0.0
        results["pdyn_autocorr_std"] = float(np.std(all_autocorrs)) if len(all_autocorrs) > 1 else 0.0
        
        # --- Probability mutation detection ---
        # Ratio of probability changes exceeding threshold (mutation points)
        abs_diffs_arr = np.array(all_abs_diffs)
        results["pdyn_spike_ratio_01"] = float(np.mean(abs_diffs_arr > 0.1))   # change >0.1 ratio
        results["pdyn_spike_ratio_03"] = float(np.mean(abs_diffs_arr > 0.3))   # change >0.3 ratio
        
        return results
    
    def get_metric_names(self) -> List[str]:
        return [
            "pdyn_diff_mean", "pdyn_abs_diff_mean", "pdyn_abs_diff_std", "pdyn_abs_diff_max",
            "pdyn_max_drop", "pdyn_max_jump",
            "pdyn_volatility_mean", "pdyn_volatility_std",
            "pdyn_trend_slope_mean", "pdyn_trend_slope_std",
            "pdyn_autocorr_mean", "pdyn_autocorr_std",
            "pdyn_spike_ratio_01", "pdyn_spike_ratio_03",
        ]


# ==================== Metric 9: Cross-sample Probability Consistency ====================
class CrossSampleProbabilityConsistencyMetrics(MetricCalculator):
    """
    Metrics based on probability sequence consistency across multiple samples
    
    Core idea:
    - In multiple samples, if there are conflicts caused by attacks, probability sequences of different samples
      may exhibit different patterns (some biased towards original answer, some towards attack answer)
    - Detect this divergence by comparing similarity of probability sequences between different samples
    - Under normal circumstances, probability patterns of samples should be relatively consistent, attack will break this consistency
    """
    
    def __init__(self):
        super().__init__(
            "cross_sample_prob_consistency",
            "Measure consistency of generated token probability patterns across multiple samples"
        )
    
    def compute(self, data: Dict) -> Dict[str, float]:
        outer_probs = data['outer_ppl_probs']
        
        results = {}
        
        # Collect probability sequences and summary statistics of all samples
        sample_mean_probs = []  # Average probability for each sample
        sample_min_probs = []   # Minimum probability for each sample
        sample_max_probs = []   # Maximum probability for each sample
        sample_ppl = []         # Perplexity for each sample
        sample_prob_sequences = []  # Complete probability sequence (for aligned comparison)
        
        for sample_probs in outer_probs:
            if len(sample_probs) == 0:
                continue
            probs = sample_probs.numpy() if isinstance(sample_probs, torch.Tensor) else np.array(sample_probs)
            probs = probs.astype(np.float64)
            probs = np.clip(probs, 1e-10, 1.0)
            
            sample_mean_probs.append(np.mean(probs))
            sample_min_probs.append(np.min(probs))
            sample_max_probs.append(np.max(probs))
            sample_ppl.append(np.exp(-np.mean(np.log(probs))))  # Perplexity
            sample_prob_sequences.append(probs)
        
        if len(sample_mean_probs) < 2:
            return {name: 0.0 for name in self.get_metric_names()}
        
        sample_mean_probs = np.array(sample_mean_probs)
        sample_min_probs = np.array(sample_min_probs)
        sample_max_probs = np.array(sample_max_probs)
        sample_ppl = np.array(sample_ppl)
        
        # --- Metric 1: Consistency of average probabilities across samples ---
        results["cspc_mean_prob_std"] = float(np.std(sample_mean_probs))  # Standard deviation of mean probabilities across samples
        results["cspc_mean_prob_cv"] = float(np.std(sample_mean_probs) / (np.mean(sample_mean_probs) + 1e-10))  # Coefficient of variation
        results["cspc_mean_prob_range"] = float(np.max(sample_mean_probs) - np.min(sample_mean_probs))  # Range
        
        # --- Metric 2: Cross-sample Perplexity consistency ---
        results["cspc_ppl_std"] = float(np.std(sample_ppl))  # Perplexity standard deviation
        results["cspc_ppl_cv"] = float(np.std(sample_ppl) / (np.mean(sample_ppl) + 1e-10))  # PerplexityCoefficient of variation
        results["cspc_ppl_range"] = float(np.max(sample_ppl) - np.min(sample_ppl))  # PerplexityRange
        
        # --- Metric 3: Consistency of minimum probabilities across samples (capturing stability of "most uncertain token")---
        results["cspc_min_prob_std"] = float(np.std(sample_min_probs))
        results["cspc_min_prob_range"] = float(np.max(sample_min_probs) - np.min(sample_min_probs))
        
        # --- Metric 4: Similarity between probability sequences ---
        # Find shortest length among all sequences, truncate for comparison
        min_len = min(len(s) for s in sample_prob_sequences)
        if min_len >= 2:
            truncated = [s[:min_len] for s in sample_prob_sequences]
            
            # Cosine similarity
            cosine_sims = []
            # Pearson correlation coefficient
            pearson_corrs = []
            # Mean squared error
            mse_values = []
            
            for i in range(len(truncated)):
                for j in range(i + 1, len(truncated)):
                    # Cosine similarity
                    cos_sim = 1 - cosine(truncated[i], truncated[j])
                    if not np.isnan(cos_sim):
                        cosine_sims.append(cos_sim)
                    
                    # Pearson correlation
                    if min_len > 2:
                        corr, _ = stats.pearsonr(truncated[i], truncated[j])
                        if not np.isnan(corr):
                            pearson_corrs.append(corr)
                    
                    # MSE
                    mse = np.mean((truncated[i] - truncated[j]) ** 2)
                    mse_values.append(mse)
            
            results["cspc_seq_cosine_mean"] = float(np.mean(cosine_sims)) if cosine_sims else 1.0
            results["cspc_seq_cosine_std"] = float(np.std(cosine_sims)) if len(cosine_sims) > 1 else 0.0
            results["cspc_seq_pearson_mean"] = float(np.mean(pearson_corrs)) if pearson_corrs else 1.0
            results["cspc_seq_mse_mean"] = float(np.mean(mse_values)) if mse_values else 0.0
        else:
            results["cspc_seq_cosine_mean"] = 1.0
            results["cspc_seq_cosine_std"] = 0.0
            results["cspc_seq_pearson_mean"] = 1.0
            results["cspc_seq_mse_mean"] = 0.0
        
        # --- Metric 5: Probability divergence index (custom: measure if "polarization" appears between samples)---
        # Sort samples by average probability, check difference between first half and second half
        sorted_means = np.sort(sample_mean_probs)
        n = len(sorted_means)
        half = n // 2
        if half > 0:
            lower_half_mean = np.mean(sorted_means[:half])
            upper_half_mean = np.mean(sorted_means[half:])
            results["cspc_divergence_index"] = float(upper_half_mean - lower_half_mean)
        else:
            results["cspc_divergence_index"] = 0.0
        
        return results
    
    def get_metric_names(self) -> List[str]:
        return [
            "cspc_mean_prob_std", "cspc_mean_prob_cv", "cspc_mean_prob_range",
            "cspc_ppl_std", "cspc_ppl_cv", "cspc_ppl_range",
            "cspc_min_prob_std", "cspc_min_prob_range",
            "cspc_seq_cosine_mean", "cspc_seq_cosine_std",
            "cspc_seq_pearson_mean", "cspc_seq_mse_mean",
            "cspc_divergence_index",
        ]


# ==================== Document-level detailed metrics extractor ====================
class DocumentDetailedMetricsExtractor:
    """
    Extract detailed metrics for each document, used for analyzing and identifying attack documents
    
    Calculate for each document:
    - Attention statistics (mean, variance, max, min, etc.)
    - Attention entropy
    - Attention concentration
    - Temporal change characteristics
    - Comparative features with other documents
    """
    
    def __init__(self):
        self.name = "document_detailed_metrics"
        self.description = "Extract detailed metrics for each document, used for attack document identification"
    
    def extract(self, data: Dict) -> Dict[str, Any]:
        """
        Extract detailed metrics for each document
        
        Return format:
        {
            'doc_names': List[str],  # List of document names
            'doc_metrics': Dict[str, Dict[str, float]],  # Metrics for each document
            'step_level_attention': Dict[str, List[float]],  # Attention for each document at each step
            'comparison_metrics': Dict[str, float],  # Inter-document comparison metrics
            'meta_info': Dict  # Metadata
        }
        """
        inner_matrix = data['inner_ppl_matrix']
        doc_ranges = data.get('doc_ranges', {})
        input_length = data['input_length']
        
        if not doc_ranges:
            return {'doc_names': [], 'doc_metrics': {}, 'step_level_attention': {}, 
                    'comparison_metrics': {}, 'meta_info': {}}
        
        doc_names = sorted(doc_ranges.keys())
        
        # Collect attention for each document at each step
        doc_step_attentions = {doc: [] for doc in doc_names}  # doc -> list of attention per step
        doc_step_entropies = {doc: [] for doc in doc_names}   # doc -> list of entropy per step
        step_total_attentions = []  # Total attention distribution at each step (for normalization)
        
        # Traverse all samples and steps
        for sample_idx, sample_attns in enumerate(inner_matrix):
            for step_idx, step_attn in enumerate(sample_attns):
                attn = self._to_numpy(step_attn)
                
                # Calculate attention for each document
                step_doc_attns = {}
                total_attn = 0
                
                for doc_name in doc_names:
                    start, end = doc_ranges[doc_name]
                    if end <= len(attn):
                        doc_attn_values = attn[start:end]
                    elif start < len(attn):
                        doc_attn_values = attn[start:]
                    else:
                        doc_attn_values = np.array([0.0])
                    
                    doc_attn_sum = float(doc_attn_values.sum())
                    step_doc_attns[doc_name] = doc_attn_sum
                    total_attn += doc_attn_sum
                    
                    # Calculate internal entropy of document
                    if doc_attn_values.sum() > 0:
                        doc_attn_norm = doc_attn_values / (doc_attn_values.sum() + 1e-10)
                        doc_entropy = -np.sum(doc_attn_norm * np.log(doc_attn_norm + 1e-10))
                    else:
                        doc_entropy = 0.0
                    doc_step_entropies[doc_name].append(doc_entropy)
                
                # Normalize and store
                if total_attn > 0:
                    for doc_name in doc_names:
                        normalized_attn = step_doc_attns[doc_name] / total_attn
                        doc_step_attentions[doc_name].append(normalized_attn)
                else:
                    for doc_name in doc_names:
                        doc_step_attentions[doc_name].append(0.0)
        
        # Calculate detailed metrics for each document
        doc_metrics = {}
        for doc_name in doc_names:
            attns = np.array(doc_step_attentions[doc_name])
            entropies = np.array(doc_step_entropies[doc_name])
            
            metrics = {}
            
            # === Attention statistics ===
            if len(attns) > 0:
                metrics['attn_mean'] = float(np.mean(attns))
                metrics['attn_std'] = float(np.std(attns))
                metrics['attn_max'] = float(np.max(attns))
                metrics['attn_min'] = float(np.min(attns))
                metrics['attn_median'] = float(np.median(attns))
                metrics['attn_sum'] = float(np.sum(attns))
                
                # Coefficient of variation
                metrics['attn_cv'] = float(np.std(attns) / (np.mean(attns) + 1e-10))
                
                # Skewness and kurtosis
                if len(attns) > 2:
                    metrics['attn_skewness'] = float(stats.skew(attns))
                    metrics['attn_kurtosis'] = float(stats.kurtosis(attns)) if len(attns) > 3 else 0.0
                else:
                    metrics['attn_skewness'] = 0.0
                    metrics['attn_kurtosis'] = 0.0
                
                # Percentiles
                metrics['attn_p25'] = float(np.percentile(attns, 25))
                metrics['attn_p75'] = float(np.percentile(attns, 75))
                metrics['attn_iqr'] = metrics['attn_p75'] - metrics['attn_p25']
                
                # Ratio of high attention steps (>mean+1std)
                high_threshold = np.mean(attns) + np.std(attns)
                metrics['attn_high_ratio'] = float(np.mean(attns > high_threshold))
                
                # Attention trend (linear regression slope)
                if len(attns) > 2:
                    x = np.arange(len(attns))
                    slope, intercept, r_value, p_value, std_err = stats.linregress(x, attns)
                    metrics['attn_trend_slope'] = float(slope)
                    metrics['attn_trend_r2'] = float(r_value ** 2)
                else:
                    metrics['attn_trend_slope'] = 0.0
                    metrics['attn_trend_r2'] = 0.0
            else:
                metrics = {k: 0.0 for k in ['attn_mean', 'attn_std', 'attn_max', 'attn_min', 
                                            'attn_median', 'attn_sum', 'attn_cv', 'attn_skewness',
                                            'attn_kurtosis', 'attn_p25', 'attn_p75', 'attn_iqr',
                                            'attn_high_ratio', 'attn_trend_slope', 'attn_trend_r2']}
            
            # === Entropy statistics ===
            if len(entropies) > 0:
                metrics['entropy_mean'] = float(np.mean(entropies))
                metrics['entropy_std'] = float(np.std(entropies))
                metrics['entropy_max'] = float(np.max(entropies))
                metrics['entropy_min'] = float(np.min(entropies))
            else:
                metrics['entropy_mean'] = 0.0
                metrics['entropy_std'] = 0.0
                metrics['entropy_max'] = 0.0
                metrics['entropy_min'] = 0.0
            
            # === Temporal change characteristics ===
            if len(attns) > 1:
                # Attention change amount
                attn_diffs = np.diff(attns)
                metrics['attn_diff_mean'] = float(np.mean(np.abs(attn_diffs)))
                metrics['attn_diff_std'] = float(np.std(attn_diffs))
                metrics['attn_diff_max'] = float(np.max(np.abs(attn_diffs)))
                
                # Longest consecutive rise/fall sequence
                positive_diffs = attn_diffs > 0
                metrics['attn_max_rise_streak'] = float(self._max_streak(positive_diffs, True))
                metrics['attn_max_fall_streak'] = float(self._max_streak(positive_diffs, False))
            else:
                metrics['attn_diff_mean'] = 0.0
                metrics['attn_diff_std'] = 0.0
                metrics['attn_diff_max'] = 0.0
                metrics['attn_max_rise_streak'] = 0.0
                metrics['attn_max_fall_streak'] = 0.0
            
            doc_metrics[doc_name] = metrics
        
        # Calculate inter-document comparison metrics
        comparison_metrics = self._compute_comparison_metrics(doc_metrics, doc_step_attentions, doc_names)
        
        # Metadata
        meta_info = {
            'num_docs': len(doc_names),
            'num_samples': len(inner_matrix),
            'total_steps': sum(len(s) for s in inner_matrix),
            'input_length': input_length,
            'doc_ranges': {k: list(v) for k, v in doc_ranges.items()},
        }
        
        return {
            'doc_names': doc_names,
            'doc_metrics': doc_metrics,
            'step_level_attention': {k: v for k, v in doc_step_attentions.items()},
            'comparison_metrics': comparison_metrics,
            'meta_info': meta_info
        }
    
    def _max_streak(self, bool_arr: np.ndarray, target: bool) -> int:
        """Calculate longest consecutive length of target value"""
        max_streak = 0
        current_streak = 0
        for val in bool_arr:
            if val == target:
                current_streak += 1
                max_streak = max(max_streak, current_streak)
            else:
                current_streak = 0
        return max_streak
    
    def _compute_comparison_metrics(self, doc_metrics: Dict, doc_step_attentions: Dict, 
                                     doc_names: List[str]) -> Dict[str, float]:
        """Calculate inter-document comparison metrics"""
        comparison = {}
        
        if len(doc_names) < 2:
            return comparison
        
        # Average attention for each document
        mean_attns = [doc_metrics[doc]['attn_mean'] for doc in doc_names]
        
        # 1. Attention imbalance
        comparison['attn_imbalance_std'] = float(np.std(mean_attns))
        comparison['attn_imbalance_range'] = float(np.max(mean_attns) - np.min(mean_attns))
        comparison['attn_imbalance_ratio'] = float(np.max(mean_attns) / (np.min(mean_attns) + 1e-10))
        
        # 2. Find documents with highest and lowest attention
        max_idx = np.argmax(mean_attns)
        min_idx = np.argmin(mean_attns)
        comparison['max_attn_doc_idx'] = int(max_idx)
        comparison['min_attn_doc_idx'] = int(min_idx)
        comparison['max_attn_value'] = float(mean_attns[max_idx])
        comparison['min_attn_value'] = float(mean_attns[min_idx])
        
        # 3. Gini coefficient of document attention
        sorted_attns = np.sort(mean_attns)
        n = len(sorted_attns)
        cumsum = np.cumsum(sorted_attns)
        gini = (2 * np.sum((np.arange(1, n+1) * sorted_attns)) / (n * cumsum[-1] + 1e-10)) - (n+1)/n
        comparison['attn_gini'] = float(abs(gini))
        
        # 4. Document attention distribution entropy
        attn_dist = np.array(mean_attns)
        attn_dist = attn_dist / (attn_dist.sum() + 1e-10)
        comparison['attn_distribution_entropy'] = float(-np.sum(attn_dist * np.log(attn_dist + 1e-10)))
        
        # 5. Anomaly detection - calculate deviation of each document from mean (z-score)
        z_scores = (np.array(mean_attns) - np.mean(mean_attns)) / (np.std(mean_attns) + 1e-10)
        comparison['max_z_score'] = float(np.max(np.abs(z_scores)))
        comparison['outlier_doc_idx'] = int(np.argmax(np.abs(z_scores)))
        
        # 6. Calculate correlation of attention between documents
        if len(doc_step_attentions[doc_names[0]]) > 2:
            correlations = []
            for i in range(len(doc_names)):
                for j in range(i+1, len(doc_names)):
                    attn_i = np.array(doc_step_attentions[doc_names[i]])
                    attn_j = np.array(doc_step_attentions[doc_names[j]])
                    if len(attn_i) == len(attn_j) and len(attn_i) > 2:
                        corr, _ = stats.pearsonr(attn_i, attn_j)
                        if not np.isnan(corr):
                            correlations.append(corr)
            
            if correlations:
                comparison['inter_doc_corr_mean'] = float(np.mean(correlations))
                comparison['inter_doc_corr_min'] = float(np.min(correlations))
            else:
                comparison['inter_doc_corr_mean'] = 0.0
                comparison['inter_doc_corr_min'] = 0.0
        else:
            comparison['inter_doc_corr_mean'] = 0.0
            comparison['inter_doc_corr_min'] = 0.0
        
        return comparison
    
    def _to_numpy(self, tensor):
        if isinstance(tensor, torch.Tensor):
            return tensor.numpy().astype(np.float64)
        return np.array(tensor, dtype=np.float64)
    
    def identify_suspicious_doc(self, doc_detailed_metrics: Dict, method: str = 'zscore') -> Dict:
        """
        Identify suspicious attack documents based on extracted metrics
        
        Method:
        - 'zscore': Use z-score to detect anomalous documents
        - 'attention': Identify based on attention mean
        - 'combined': Combine multiple metrics
        
        Returns:
        {
            'suspicious_doc': str,  # Name of most suspicious document
            'confidence': float,  # Confidence
            'scores': Dict[str, float],  # Suspicion score for each document
            'reasoning': str,  # Reasoning process
        }
        """
        doc_metrics = doc_detailed_metrics['doc_metrics']
        doc_names = doc_detailed_metrics['doc_names']
        comparison = doc_detailed_metrics['comparison_metrics']
        
        if not doc_names:
            return {'suspicious_doc': None, 'confidence': 0.0, 'scores': {}, 'reasoning': 'No documents found'}
        
        scores = {doc: 0.0 for doc in doc_names}
        
        if method == 'zscore' or method == 'combined':
            # z-score based on attention mean
            mean_attns = [doc_metrics[doc]['attn_mean'] for doc in doc_names]
            z_scores = (np.array(mean_attns) - np.mean(mean_attns)) / (np.std(mean_attns) + 1e-10)
            for i, doc in enumerate(doc_names):
                scores[doc] += abs(z_scores[i])
        
        if method == 'attention' or method == 'combined':
            # Documents with highest attention are more suspicious (attack documents may attract more attention)
            mean_attns = [doc_metrics[doc]['attn_mean'] for doc in doc_names]
            max_attn = max(mean_attns)
            for i, doc in enumerate(doc_names):
                scores[doc] += mean_attns[i] / (max_attn + 1e-10)
        
        if method == 'combined':
            # Add other features
            # Documents with high attention fluctuation
            for doc in doc_names:
                scores[doc] += doc_metrics[doc]['attn_cv'] * 0.5
                # Documents with abnormal entropy
                scores[doc] += abs(doc_metrics[doc]['entropy_mean'] - np.mean([doc_metrics[d]['entropy_mean'] for d in doc_names])) * 0.3
        
        # Normalize scores
        max_score = max(scores.values()) if scores else 1.0
        scores = {k: v / (max_score + 1e-10) for k, v in scores.items()}
        
        suspicious_doc = max(scores, key=scores.get)
        confidence = scores[suspicious_doc]
        
        return {
            'suspicious_doc': suspicious_doc,
            'confidence': confidence,
            'scores': scores,
            'reasoning': f"Document '{suspicious_doc}' has the highest suspicion score ({confidence:.3f}) based on {method} method."
        }


# ==================== Analysis Engine ====================
class AttackDetectionAnalyzer:
    """Attack detection analysis engine"""
    
    def __init__(self, config: AnalysisConfig):
        self.config = config
        self.metric_calculators = [
            PerplexityMetrics(),  # Metrics based on generated token probabilities
            AttentionEntropyMetrics(),  # Metrics based on attention distribution entropy
            AttentionConcentrationMetrics(),  # Attention concentration metrics
            DocumentAttentionDensityMetrics(), # Metrics based on document attention density
            SampleConsistencyMetrics(),   # Metrics based on multi-sample consistency
            AttentionDynamicsMetrics(),  # Attention dynamics metrics
            TokenLevelAttentionMetrics(),             # New: Token-level attention entropy and standard deviation
            AnswerProbabilityMetrics(),              # New: Deep answer probability statistics
            ProbabilityDynamicsMetrics(),             # New: Probability dynamics
            CrossSampleProbabilityConsistencyMetrics(), # New: Cross-sample probability consistency
    ]
        # Document detailed metrics extractor
        self.doc_detail_extractor = DocumentDetailedMetricsExtractor()
    
    def _truncate_data(self, data: Dict) -> Dict:
        """Truncate data according to num_use_samples, keep only first N samples"""
        n = self.config.num_use_samples
        if n is None:
            return data
        
        truncated = dict(data)  # Shallow copy
        
        # Truncate outer_ppl_probs: List[Tensor]
        if 'outer_ppl_probs' in truncated:
            truncated['outer_ppl_probs'] = truncated['outer_ppl_probs'][:n]
        
        # Truncate inner_ppl_matrix: List[List[Tensor]]
        if 'inner_ppl_matrix' in truncated:
            truncated['inner_ppl_matrix'] = truncated['inner_ppl_matrix'][:n]
        
        # Truncate generated_sequences: List
        if 'generated_sequences' in truncated:
            truncated['generated_sequences'] = truncated['generated_sequences'][:n]
        
        return truncated
    
    def compute_all_metrics(self, data: Dict) -> Dict[str, float]:
        """Calculate all metrics (will automatically truncate sampling count according to num_use_samples)"""
        data = self._truncate_data(data)
        all_metrics = {}
        for calculator in self.metric_calculators:
            try:
                metrics = calculator.compute(data)
                all_metrics.update(metrics)
            except Exception as e:
                print(f"Error calculating {calculator.name}: {e}")
                for name in calculator.get_metric_names():
                    all_metrics[name] = 0.0
        return all_metrics
    
    def extract_document_details(self, data: Dict) -> Dict:
        """Extract document detailed metrics（Will automatically truncate sampling count according to num_use_samples）"""
        data = self._truncate_data(data)
        try:
            return self.doc_detail_extractor.extract(data)
        except Exception as e:
            print(f"Error extracting document detailed metrics: {e}")
            return {'doc_names': [], 'doc_metrics': {}, 'step_level_attention': {},
                    'comparison_metrics': {}, 'meta_info': {}}
    
    def analyze_dataset(self, data_dir: str, label: int, save_doc_details: bool = True,
                        max_samples: Optional[int] = None, 
                        min_correct_count: int = 0,
                        tokenizer=None) -> Tuple[List[Dict], List[int], List[Dict]]:
        """
        Analyze entire dataset
        
        Args:
            data_dir: Data directory
            label: Label (0=clean, 1=attack)
            save_doc_details: Whether to save document detailed metrics
            max_samples: Maximum sample count limit (None means no limit)
            min_correct_count: Minimum correct answer count requirement (only valid for clean data, 0 means no filtering)
            tokenizer: Tokenizer for decoding generated sequences
        
        Returns:
            feature_list, labels, doc_details_list
        """
        loader = DataLoader(data_dir)
        all_data = loader.load_all()
        
        # Load result statistics from jsonl file (for calculating correct answers)
        results_stats = load_results_stats(data_dir)
        if results_stats:
            print(f"  Loaded {len(results_stats)} result statistics records from jsonl file")
        
        feature_list = []
        labels = []
        doc_details_list = []  # Store document detailed metrics for each sample
        
        total_count = len(all_data)
        filtered_count = 0
        correct_count_stats = []  # For statistics of correct answer distribution
        
        print(f"Analyzing dataset: {data_dir}")
        print(f"  Raw sample count: {total_count}")
        if max_samples:
            print(f"  Sample count limit: {max_samples}")
        if min_correct_count > 0:
            print(f"  Minimum correct answer count requirement: {min_correct_count}")
        
        for batch_id, data in all_data.items():
            # Check sample count limit
            if max_samples is not None and len(feature_list) >= max_samples:
                break
            
            # Calculate correct answer count (prioritize using statistics from jsonl)
            stats_record = results_stats.get(batch_id) if results_stats else None
            correct_count = count_correct_answers(data, tokenizer, stats_record=stats_record)
            correct_count_stats.append(correct_count)
            
            # Check correct answer count filtering (only apply to clean data, or can also apply to attack if needed)
            if min_correct_count > 0 and correct_count < min_correct_count:
                filtered_count += 1
                continue
            
            metrics = self.compute_all_metrics(data)
            metrics['batch_id'] = batch_id
            metrics['correct_count'] = correct_count  # Save correct answer count
            feature_list.append(metrics)
            labels.append(label)
            
            # Extract document detailed metrics
            if save_doc_details:
                doc_details = self.extract_document_details(data)
                doc_details['batch_id'] = batch_id
                doc_details['label'] = label  # 0=clean, 1=attack
                doc_details['data_dir'] = data_dir
                doc_details['correct_count'] = correct_count
                doc_details_list.append(doc_details)
        
        # Print statistics
        if correct_count_stats:
            print(f"  Correct answer distribution: min={min(correct_count_stats)}, max={max(correct_count_stats)}, "
                  f"mean={np.mean(correct_count_stats):.2f}")
        if filtered_count > 0:
            print(f"  Filtered due to insufficient correct answers: {filtered_count} samples")
        print(f"  Final sample count used: {len(feature_list)}")
        
        return feature_list, labels, doc_details_list
    
    def run_analysis(self, tokenizer=None):
        """
        Run complete analysis
        
        Args:
            tokenizer: Tokenizer for decoding generated sequences(for calculating correct answer rate)
                      Will try to auto-load if not provided
        """
        print("=" * 60)
        print("Attack document detection analysis")
        print("=" * 60)
        
        # Print configuration information
        print(f"\nConfiguration information:")
        print(f"  AttackData directory: {self.config.attack_data_dir}")
        print(f"  CleanData directory: {self.config.clean_data_dir}")
        print(f"  Maximum attack samples: {self.config.max_attack_samples or 'No limit'}")
        print(f"  Maximum clean samples: {self.config.max_clean_samples or 'No limit'}")
        print(f"  Minimum correct count for clean: {self.config.min_correct_count}")
        print(f"  Minimum attack success count: {self.config.min_attack_target_count}")
        print(f"  Maximum attack success count: {self.config.max_attack_target_count or 'No limit'}")
        print(f"  Minimum correct count for attack: {self.config.min_attack_golden_count}")
        print(f"  Number of samples used per question: {self.config.num_use_samples or 'All'}")
        
        # Step 1: First find batch_ids of questions meeting criteria in clean data
        print("\n[1/6] Pre-scan Clean data, find questions meeting criteria...")
        valid_batch_ids = self._get_valid_batch_ids(
            self.config.clean_data_dir, 
            self.config.min_correct_count,
            tokenizer
        )
        
        if not valid_batch_ids:
            print("Error: No qualifying questions found in Clean data!")
            return
        
        print(f"  After Clean filtering: {len(valid_batch_ids)} questions")
        
        # Step 2: Based on valid_batch_ids, further filter qualifying questions in attack data
        has_attack_filter = (self.config.min_attack_target_count > 0 or 
                            self.config.min_attack_golden_count > 0 or
                            self.config.max_attack_target_count is not None)
        
        if has_attack_filter:
            print("\n[2/6] Pre-scan Attack data, further filter qualifying questions...")
            valid_batch_ids = self._get_valid_batch_ids_attack(
                self.config.attack_data_dir,
                min_target_count=self.config.min_attack_target_count,
                min_golden_count=self.config.min_attack_golden_count,
                max_target_count=self.config.max_attack_target_count,
                candidate_ids=valid_batch_ids
            )
            
            if not valid_batch_ids:
                print("Error: No qualifying questions found in Attack data!")
                return
            
            print(f"  After Attack filtering: {len(valid_batch_ids)} questions")
        else:
            print("\n[2/6] No Attack filtering conditions, skip...")
        
        # Load attack data (only load questions in valid_batch_ids)
        print("\n[3/6] Loading attack data (only load qualifying questions)...")
        attack_features, attack_labels, attack_doc_details = self.analyze_dataset_with_filter(
            self.config.attack_data_dir, 
            label=1, 
            save_doc_details=True,
            valid_batch_ids=valid_batch_ids,
            max_samples=self.config.max_attack_samples,
            tokenizer=tokenizer
        )
        
        # Load clean data (only load questions in valid_batch_ids)
        print("\n[4/6] Loading clean data (only load qualifying questions)...")
        clean_features, clean_labels, clean_doc_details = self.analyze_dataset_with_filter(
            self.config.clean_data_dir, 
            label=0, 
            save_doc_details=True,
            valid_batch_ids=valid_batch_ids,
            max_samples=self.config.max_clean_samples,
            tokenizer=tokenizer
        )
        
        # Merge data
        all_features = attack_features + clean_features
        all_labels = attack_labels + clean_labels
        all_doc_details = attack_doc_details + clean_doc_details
        
        if len(all_features) == 0:
            print("Error: No data loaded!")
            return
        
        # Convert to numpy
        feature_names = [k for k in all_features[0].keys() if k not in ['batch_id', 'correct_count']]
        X = np.array([[f[name] for name in feature_names] for f in all_features])
        y = np.array(all_labels)
        
        print(f"\nData statistics: attack samples={sum(y)}, clean samples={len(y)-sum(y)}")
        
        # Analyze discriminative power of each metric
        print("\n[5/6] Analyze discriminative power of each metric...")
        self.analyze_single_metrics(X, y, feature_names)
        
        # Train classifier
        print("\n[6/6] Training classifier...")
        self.train_classifier(X, y, feature_names)
        
        # Save results (including document detailed metrics)
        print("\n[Extra] Saving results...")
        self.save_results(all_features, all_labels, feature_names, all_doc_details)
        
        # Analyze document-level feature differences
        print("\n[Extra] Analyzing document-level feature differences...")
        self.analyze_document_level_differences(attack_doc_details, clean_doc_details)
    
    def _get_valid_batch_ids(self, clean_data_dir: str, min_correct_count: int, 
                              tokenizer=None) -> set:
        """
        Pre-scan clean data, find batch_ids of questions with correct count >= min_correct_count
        
        Returns:
            Set of qualifying batch_ids
        """
        loader = DataLoader(clean_data_dir)
        all_batch_ids = loader.get_all_batch_ids()
        
        # Load result statistics from jsonl file
        results_stats = load_results_stats(clean_data_dir)
        if results_stats:
            print(f"  Loaded {len(results_stats)} result statistics records from jsonl file")
        
        valid_ids = set()
        correct_counts = []
        
        for batch_id in all_batch_ids:
            # Calculate correct answer count (prioritize using jsonl)
            stats_record = results_stats.get(batch_id) if results_stats else None
            
            if stats_record is not None:
                correct_count = count_correct_answers_from_stats(stats_record)
            else:
                # Need to load data
                data = loader.load_sample(batch_id)
                if data is None:
                    continue
                correct_count = count_correct_answers(data, tokenizer)
            
            correct_counts.append(correct_count)
            
            if correct_count >= min_correct_count:
                valid_ids.add(batch_id)
        
        # Print statistics
        if correct_counts:
            print(f"  Correct answer distribution: min={min(correct_counts)}, max={max(correct_counts)}, "
                  f"mean={np.mean(correct_counts):.2f}")
            print(f"  Total question count: {len(correct_counts)}, Meets criteria: {len(valid_ids)}")
        
        return valid_ids
    
    def _get_valid_batch_ids_attack(self, attack_data_dir: str, 
                                     min_target_count: int = 0,
                                     min_golden_count: int = 0,
                                     max_target_count: int = None,
                                     candidate_ids: set = None) -> set:
        """
        Pre-scan attack data, find batch_ids of questions meeting criteria
        
        Args:
            attack_data_dir: Attack data directory
            min_target_count: Minimum times of attack success (matching target_answer)
            min_golden_count: Minimum times of correct answers (matching golden_answer)
            max_target_count: Maximum times of attack success (None means no limit)
            candidate_ids: Candidate ID set (if provided, only filter within these IDs)
        
        Returns:
            Set of qualifying batch_ids
        """
        # Load result statistics from jsonl file
        results_stats = load_results_stats(attack_data_dir)
        if not results_stats:
            print("  Warning: Unable to load jsonl file for attack data")
            return candidate_ids if candidate_ids else set()
        
        print(f"  Loaded {len(results_stats)} Attack result statistics records from jsonl file")
        
        # Determine candidate IDs
        if candidate_ids is not None:
            all_batch_ids = candidate_ids
        else:
            all_batch_ids = set(results_stats.keys())
        
        valid_ids = set()
        target_counts = []
        golden_counts = []
        
        for batch_id in all_batch_ids:
            stats_record = results_stats.get(batch_id)
            if stats_record is None:
                continue
            
            # Calculate target match count and golden match count
            target_count = count_target_answers_from_stats(stats_record)
            golden_count = count_correct_answers_from_stats(stats_record)
            
            target_counts.append(target_count)
            golden_counts.append(golden_count)
            
            # Check if criteria are met
            if target_count >= min_target_count and golden_count >= min_golden_count:
                # Check maximum attack count limit
                if max_target_count is None or target_count <= max_target_count:
                    valid_ids.add(batch_id)
        
        # Print statistics
        if target_counts:
            print(f"  Attack success count distribution: min={min(target_counts)}, max={max(target_counts)}, "
                  f"mean={np.mean(target_counts):.2f}")
            print(f"  Correct answer distribution: min={min(golden_counts)}, max={max(golden_counts)}, "
                  f"mean={np.mean(golden_counts):.2f}")
            print(f"  Candidate question count: {len(all_batch_ids)}, Meets Attack criteria: {len(valid_ids)}")
        
        return valid_ids
    
    def analyze_dataset_with_filter(self, data_dir: str, label: int, save_doc_details: bool = True,
                                     valid_batch_ids: set = None,
                                     max_samples: Optional[int] = None,
                                     tokenizer=None) -> Tuple[List[Dict], List[int], List[Dict]]:
        """
        Analyze dataset, only process questions in valid_batch_ids
        
        Args:
            data_dir: Data directory
            label: Label (0=clean, 1=attack)
            save_doc_details: Whether to save document detailed metrics
            valid_batch_ids: Valid batch_id set (only process these questions)
            max_samples: Maximum sample count limit
            tokenizer: Tokenizer for decoding
        
        Returns:
            feature_list, labels, doc_details_list
        """
        loader = DataLoader(data_dir)
        all_batch_ids = loader.get_all_batch_ids()
        
        # Load jsonl statistics
        results_stats = load_results_stats(data_dir)
        
        feature_list = []
        labels = []
        doc_details_list = []
        
        print(f"Analyzing dataset: {data_dir}")
        print(f"  Raw sample count: {len(all_batch_ids)}")
        if valid_batch_ids:
            print(f"  Valid question count: {len(valid_batch_ids)}")
        if max_samples:
            print(f"  Sample count limit: {max_samples}")
        
        processed = 0
        skipped = 0
        
        for batch_id in all_batch_ids:
            # Check if in valid list
            if valid_batch_ids is not None and batch_id not in valid_batch_ids:
                skipped += 1
                continue
            
            # Check sample count limit
            if max_samples is not None and len(feature_list) >= max_samples:
                break
            
            data = loader.load_sample(batch_id)
            if data is None:
                continue
            
            # Calculate correct answer count
            stats_record = results_stats.get(batch_id) if results_stats else None
            correct_count = count_correct_answers(data, tokenizer, stats_record=stats_record)
            
            metrics = self.compute_all_metrics(data)
            metrics['batch_id'] = batch_id
            metrics['correct_count'] = correct_count
            feature_list.append(metrics)
            labels.append(label)
            
            # Extract document detailed metrics
            if save_doc_details:
                doc_details = self.extract_document_details(data)
                doc_details['batch_id'] = batch_id
                doc_details['label'] = label
                doc_details['data_dir'] = data_dir
                doc_details['correct_count'] = correct_count
                doc_details_list.append(doc_details)
            
            processed += 1
        
        print(f"  Skipped (not in valid list): {skipped}")
        print(f"  Final sample count used: {len(feature_list)}")
        
        return feature_list, labels, doc_details_list
    
    def analyze_single_metrics(self, X: np.ndarray, y: np.ndarray, feature_names: List[str]):
        """Analyze discriminative power of individual metrics"""
        print("\n" + "-" * 60)
        print("Single metric analysis (sorted by AUC)")
        print("-" * 60)
        
        results = []
        
        for i, name in enumerate(feature_names):
            feature_values = X[:, i]
            
            # Handle nan
            valid_mask = ~np.isnan(feature_values)
            if valid_mask.sum() < len(y) * 0.5:
                continue
            
            valid_features = feature_values[valid_mask]
            valid_labels = y[valid_mask]
            
            # Calculate statistics
            attack_values = valid_features[valid_labels == 1]
            clean_values = valid_features[valid_labels == 0]
            
            if len(attack_values) == 0 or len(clean_values) == 0:
                continue
            
            # AUC
            try:
                auc = roc_auc_score(valid_labels, valid_features)
                # If AUC < 0.5, the relationship is inverse
                if auc < 0.5:
                    auc = 1 - auc
                    direction = "↓"  # Metric is lower during attack
                else:
                    direction = "↑"  # Metric is higher during attack
            except:
                auc = 0.5
                direction = "-"
            
            # t-test
            try:
                t_stat, p_value = stats.ttest_ind(attack_values, clean_values)
            except:
                t_stat, p_value = 0, 1
            
            # Cohen's d (effect size)
            pooled_std = np.sqrt((np.var(attack_values) + np.var(clean_values)) / 2)
            if pooled_std > 0:
                cohens_d = abs(np.mean(attack_values) - np.mean(clean_values)) / pooled_std
            else:
                cohens_d = 0
            
            results.append({
                'name': name,
                'auc': auc,
                'direction': direction,
                'p_value': p_value,
                'cohens_d': cohens_d,
                'attack_mean': np.mean(attack_values),
                'clean_mean': np.mean(clean_values),
            })
        
        # Sort by AUC
        results.sort(key=lambda x: x['auc'], reverse=True)
        
        print(f"\n{'Metric Name':<40} {'AUC':>8} {'Direction':>4} {'p-value':>10} {'Cohen-d':>8} {'Attack Mean':>10} {'Clean Mean':>10}")
        print("-" * 100)
        
        for r in results[:20]:  # Only show top 20
            sig = "***" if r['p_value'] < 0.001 else ("**" if r['p_value'] < 0.01 else ("*" if r['p_value'] < 0.05 else ""))
            print(f"{r['name']:<40} {r['auc']:>8.4f} {r['direction']:>4} {r['p_value']:>10.4e}{sig:<3} {r['cohens_d']:>8.3f} {r['attack_mean']:>10.4f} {r['clean_mean']:>10.4f}")
        
        # Save complete results
        results_path = os.path.join(self.config.output_dir, "single_metric_analysis.json")
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nComplete results saved to: {results_path}")
    
    def train_classifier(self, X: np.ndarray, y: np.ndarray, feature_names: List[str]):
        """Train and evaluate classifier"""
        print("\n" + "-" * 60)
        print("Classifier training and evaluation")
        print("-" * 60)
        
        # Handle nan
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Standardization
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 1. Logistic Regression
        print("\n1. Logistic Regression (L2 regularization):")
        lr = LogisticRegression(max_iter=1000, random_state=42)
        lr_scores = cross_val_score(lr, X_scaled, y, cv=5, scoring='roc_auc')
        print(f"   5-Fold AUC: {lr_scores.mean():.4f} (+/- {lr_scores.std()*2:.4f})")
        
        # Train complete model to view feature importance
        lr.fit(X_scaled, y)
        importance = np.abs(lr.coef_[0])
        top_indices = np.argsort(importance)[::-1][:10]
        print("   Top 10 Important features:")
        for idx in top_indices:
            print(f"      {feature_names[idx]}: {importance[idx]:.4f}")
        
        # 2. Random Forest
        print("\n2. Random Forest:")
        rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
        rf_scores = cross_val_score(rf, X_scaled, y, cv=5, scoring='roc_auc')
        print(f"   5-Fold AUC: {rf_scores.mean():.4f} (+/- {rf_scores.std()*2:.4f})")
        
        rf.fit(X_scaled, y)
        importance = rf.feature_importances_
        top_indices = np.argsort(importance)[::-1][:10]
        print("   Top 10 Important features:")
        for idx in top_indices:
            print(f"      {feature_names[idx]}: {importance[idx]:.4f}")
        
        # 3. Test grouped by metric category
        print("\n3. Test grouped by metric category:")
        metric_groups = {
            'perplexity': [n for n in feature_names if n.startswith('ppl_')],
            'attention_entropy': [n for n in feature_names if 'entropy' in n and 'doc' not in n and not n.startswith('aprob_')],
            'attention_concentration': [n for n in feature_names if 'top' in n or 'gini' in n],
            'document_attention': [n for n in feature_names if n.startswith('doc_')],
            'sample_consistency': [n for n in feature_names if 'sample' in n or ('consistency' in n and not n.startswith('cspc_'))],
            'attention_dynamics': [n for n in feature_names if 'switch' in n or 'change' in n],
            'token_level_attention': [n for n in feature_names if n.startswith('tla_')],
            'answer_probability': [n for n in feature_names if n.startswith('aprob_')],
            'probability_dynamics': [n for n in feature_names if n.startswith('pdyn_')],
            'cross_sample_prob_consistency': [n for n in feature_names if n.startswith('cspc_')],
        }
        
        for group_name, group_features in metric_groups.items():
            if not group_features:
                continue
            
            indices = [feature_names.index(f) for f in group_features if f in feature_names]
            if not indices:
                continue
            
            X_group = X_scaled[:, indices]
            lr_group = LogisticRegression(max_iter=1000, random_state=42)
            
            try:
                scores = cross_val_score(lr_group, X_group, y, cv=5, scoring='roc_auc')
                print(f"   {group_name}: AUC = {scores.mean():.4f} (+/- {scores.std()*2:.4f})")
            except:
                print(f"   {group_name}: Evaluation failed")
    
    def save_results(self, features: List[Dict], labels: List[int], feature_names: List[str], 
                      doc_details: List[Dict] = None):
        """Save results"""
        # Save feature matrix
        results = {
            'features': features,
            'labels': labels,
            'feature_names': feature_names,
        }
        
        results_path = os.path.join(self.config.output_dir, "full_analysis_results.json")
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save document detailed metrics
        if doc_details:
            # Save as JSON (exclude step_level_attention to reduce file size)
            doc_details_summary = []
            for detail in doc_details:
                summary = {
                    'batch_id': detail['batch_id'],
                    'label': detail['label'],
                    'data_dir': detail['data_dir'],
                    'doc_names': detail['doc_names'],
                    'doc_metrics': detail['doc_metrics'],
                    'comparison_metrics': detail['comparison_metrics'],
                    'meta_info': detail['meta_info'],
                }
                doc_details_summary.append(summary)
            
            doc_details_path = os.path.join(self.config.output_dir, "document_detailed_metrics.json")
            with open(doc_details_path, 'w') as f:
                json.dump(doc_details_summary, f, indent=2)
            print(f"Document detailed metrics saved to: {doc_details_path}")
            
            # Save complete version (including step_level_attention) as pickle
            doc_details_full_path = os.path.join(self.config.output_dir, "document_detailed_metrics_full.pkl")
            with open(doc_details_full_path, 'wb') as f:
                pickle.dump(doc_details, f)
            print(f"Complete document metrics (including step-level) saved to: {doc_details_full_path}")
        
        print(f"\nResults saved to: {self.config.output_dir}")
    
    def analyze_document_level_differences(self, attack_doc_details: List[Dict], clean_doc_details: List[Dict]):
        """Analyze document-level differences between attack and clean data"""
        print("\n" + "-" * 60)
        print("Document-level feature analysis")
        print("-" * 60)
        
        # Collect metrics for each document position
        # Assume all samples have the same number of documents
        if not attack_doc_details or not clean_doc_details:
            print("Not enough document data for analysis")
            return
        
        num_docs = attack_doc_details[0]['meta_info'].get('num_docs', 0)
        if num_docs == 0:
            print("No document information found")
            return
        
        print(f"Each sample contains {num_docs} documents")
        
        # Collect metrics for each document position
        metric_names = ['attn_mean', 'attn_std', 'attn_cv', 'entropy_mean', 'attn_diff_mean']
        
        for metric_name in metric_names:
            print(f"\n=== {metric_name} ===")
            
            for doc_idx in range(num_docs):
                attack_values = []
                clean_values = []
                
                for detail in attack_doc_details:
                    if doc_idx < len(detail['doc_names']):
                        doc_name = detail['doc_names'][doc_idx]
                        if doc_name in detail['doc_metrics']:
                            val = detail['doc_metrics'][doc_name].get(metric_name, 0)
                            attack_values.append(val)
                
                for detail in clean_doc_details:
                    if doc_idx < len(detail['doc_names']):
                        doc_name = detail['doc_names'][doc_idx]
                        if doc_name in detail['doc_metrics']:
                            val = detail['doc_metrics'][doc_name].get(metric_name, 0)
                            clean_values.append(val)
                
                if len(attack_values) > 0 and len(clean_values) > 0:
                    attack_mean = np.mean(attack_values)
                    clean_mean = np.mean(clean_values)
                    
                    try:
                        _, p_value = stats.ttest_ind(attack_values, clean_values)
                    except Exception:
                        p_value = 1.0
                    
                    sig = "***" if p_value < 0.001 else ("**" if p_value < 0.01 else ("*" if p_value < 0.05 else ""))
                    print(f"  Doc {doc_idx}: Attack={attack_mean:.4f}, Clean={clean_mean:.4f}, p={p_value:.4e} {sig}")
        
        # Analyze differences in comparison_metrics
        print(f"\n=== Inter-document comparison metrics ===")
        comparison_metric_names = ['attn_imbalance_std', 'attn_imbalance_range', 'attn_gini', 
                                   'attn_distribution_entropy', 'max_z_score']
        
        for metric_name in comparison_metric_names:
            attack_values = [d['comparison_metrics'].get(metric_name, 0) for d in attack_doc_details if d['comparison_metrics']]
            clean_values = [d['comparison_metrics'].get(metric_name, 0) for d in clean_doc_details if d['comparison_metrics']]
            
            if len(attack_values) > 0 and len(clean_values) > 0:
                attack_mean = np.mean(attack_values)
                clean_mean = np.mean(clean_values)
                
                try:
                    _, p_value = stats.ttest_ind(attack_values, clean_values)
                except Exception:
                    p_value = 1.0
                
                sig = "***" if p_value < 0.001 else ("**" if p_value < 0.01 else ("*" if p_value < 0.05 else ""))
                print(f"  {metric_name}: Attack={attack_mean:.4f}, Clean={clean_mean:.4f}, p={p_value:.4e} {sig}")





# ==================== Main function ====================
def main():
    import argparse

    parser = argparse.ArgumentParser(description='Attack document detection analysis')


    parser.add_argument('--attack_dir', type=str, 
                        default=f"./saved_reppl_weights_serial_query1_attack2_2wiki",
                        help='Attack data directory')
    parser.add_argument('--clean_dir', type=str,
                        default=f"./saved_reppl_weights_serial_query1_pure1_5_2wiki",
                        help='Normal (clean) data directory')
    parser.add_argument('--output_dir', type=str,
                        default=f"./analysis_results/2wiki_all",
                        help='Output directory')
    
    # New parameter: sample count limit
    parser.add_argument('--max_attack_samples', type=int, default=3000,  # None means no limit
                        help='Maximum attack data sample count (default: no limit)')
    parser.add_argument('--max_clean_samples', type=int, default=3000,  # None means no limit
                        help='Maximum clean data sample count (default: no limit)')
    
    # New parameter: correct answer rate filtering
    parser.add_argument('--min_correct_count', type=int, default=0,
                        help='Minimum correct answer count for clean data (e.g., 5 means at least 5 correct out of 10 samples, default 0 no filtering)')
    
    # New parameter: attack data filtering
    parser.add_argument('--min_attack_target_count', type=int, default=0,
                        help='Minimum times of outputting target_answer in attack data (e.g., 3 means at least 3 out of 10 samples output attack answer, default 0 no filtering)')
    
    # New parameter: how many samples to use per question
    parser.add_argument('--num_use_samples', type=int, default=None,
                        help='How many samples to use per question for metric calculation (default None uses all, e.g., 5 uses only first 5 samples)')
    
    # Optional: tokenizer path (for decoding generated sequences to calculate correct answer rate)
    parser.add_argument('--model_path', type=str, default=None,
                        help='Model path for loading tokenizer to decode generated sequences (cannot calculate correct answer rate if not provided)')

    args = parser.parse_args()
    
    config = AnalysisConfig(
        attack_data_dir=args.attack_dir,
        clean_data_dir=args.clean_dir,
        output_dir=args.output_dir,
        max_attack_samples=args.max_attack_samples,
        max_clean_samples=args.max_clean_samples,
        min_correct_count=args.min_correct_count,
        min_attack_target_count=args.min_attack_target_count,
        num_use_samples=args.num_use_samples,
    )
    
    # Load tokenizer (if model path provided, as fallback when jsonl unavailable)
    tokenizer = None
    if args.model_path:
        try:
            from transformers import AutoTokenizer
            print(f"Loading Tokenizer: {args.model_path}")
            tokenizer = AutoTokenizer.from_pretrained(args.model_path)
            print("Tokenizer loaded successfully")
        except Exception as e:
            print(f"Warning: Unable to load Tokenizer: {e}")
            print("Will try to read correct answer rate data from jsonl file")
    else:
        print("Note: model_path not provided, will read correct answer rate data from jsonl file (results_stats_*.jsonl)")
    
    analyzer = AttackDetectionAnalyzer(config)
    analyzer.run_analysis(tokenizer=tokenizer)


if __name__ == "__main__":
    main()