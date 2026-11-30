import torch
import torch.nn as nn
from transformers import AutoModel

class TourismClassifier(nn.Module):
    def __init__(self, model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", hidden_size=256, num_classes=8, architecture="B", dropout=0.3):
        super(TourismClassifier, self).__init__()
        if architecture not in ("A", "B", "C"):
            raise ValueError("architecture must be A, B, or C")
        if not isinstance(hidden_size, int) or hidden_size < 1 or not 0 <= dropout < 1:
            raise ValueError("hidden_size must be positive and dropout must be in [0, 1)")
        self.architecture = architecture
        self.outputs_logits = architecture == "A"
        
        # Load the SBERT backbone
        self.sbert = AutoModel.from_pretrained(model_name)
        
        # Freeze SBERT weights since we only use it as an embedding extractor
        for param in self.sbert.parameters():
            param.requires_grad = False
            
        # Business story and offerings each produce 384 features: 384 * 2 = 768.
        sbert_out_dim = self.sbert.config.hidden_size
        concat_dim = sbert_out_dim * 2
        
        # Classification head
        layers = [
            nn.Linear(concat_dim, hidden_size),
            nn.ReLU() if architecture == "A" else nn.GELU(),
        ]
        if architecture == "C":
            layers.append(nn.LayerNorm(hidden_size))
        layers.extend([
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        ])
        if not self.outputs_logits:
            layers.append(nn.Sigmoid())
        self.classifier = nn.Sequential(*layers)

    def train(self, mode=True):
        super().train(mode)
        self.sbert.eval()
        return self

    def mean_pooling(self, model_output, attention_mask):
        """
        Mean Pooling - Take attention mask into account for correct averaging
        """
        token_embeddings = model_output[0] # First element of model_output contains all token embeddings
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def forward(self, story_input_ids, story_attention_mask,
                      services_input_ids, services_attention_mask):
        
        # We wrap SBERT execution in no_grad to ensure no gradients are computed for the backbone
        # Even though requires_grad=False is set, this saves memory and computation.
        with torch.no_grad():
            # 1. Business story embedding
            story_out = self.sbert(input_ids=story_input_ids, attention_mask=story_attention_mask)
            story_emb = self.mean_pooling(story_out, story_attention_mask)
            
            # 2. Services/products embedding
            serv_out = self.sbert(input_ids=services_input_ids, attention_mask=services_attention_mask)
            serv_emb = self.mean_pooling(serv_out, services_attention_mask)
        
        # Concatenate the two embeddings
        # Shape: (batch_size, concat_dim)
        concatenated = torch.cat((story_emb, serv_emb), dim=1)
        
        # Pass through the classification hidden layers
        logits = self.classifier(concatenated)
        
        # A returns logits; B and C apply Sigmoid in the classification head.
        return logits

def get_model(architecture="B", hidden_size=256, dropout=0.3):
    """
    Returns an instance of the TourismClassifier.
    """
    return TourismClassifier(architecture=architecture, hidden_size=hidden_size, dropout=dropout)

if __name__ == "__main__":
    # Dummy verification script
    print("Testing TourismClassifier initialization and forward pass...")
    model = get_model()
    
    # Create dummy input tensors for a batch of 2
    dummy_input_ids = torch.randint(0, 1000, (2, 32))
    dummy_attention_mask = torch.ones((2, 32))
    
    logits = model(
        story_input_ids=dummy_input_ids, story_attention_mask=dummy_attention_mask,
        services_input_ids=dummy_input_ids, services_attention_mask=dummy_attention_mask
    )
    
    print(f"Output logits shape: {logits.shape}")
    assert logits.shape == (2, 8), "Output shape should be (batch_size, 8)"
    print("Test passed successfully!")
