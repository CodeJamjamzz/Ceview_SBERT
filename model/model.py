import torch
import torch.nn as nn
from transformers import AutoModel

class TourismClassifier(nn.Module):
    def __init__(self, model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", hidden_size=256, num_classes=8, architecture="B", dropout=0.3):
        super(TourismClassifier, self).__init__()
        if architecture not in ("A", "B", "C", "D", "E", "F"):
            raise ValueError("architecture must be A, B, C, D, E, or F")
        if not isinstance(hidden_size, int) or hidden_size < 1 or not 0 <= dropout < 1:
            raise ValueError("hidden_size must be positive and dropout must be in [0, 1)")
        self.architecture = architecture
        self.outputs_logits = architecture in ("A", "D", "E", "F")
        self.unfrozen_backbone_layers = {"D": 1, "E": 2}.get(architecture, 0)
        
        # Load the SBERT backbone
        self.sbert = AutoModel.from_pretrained(model_name)
        
        # Freeze SBERT weights since we only use it as an embedding extractor
        for param in self.sbert.parameters():
            param.requires_grad = False
        if self.unfrozen_backbone_layers:
            transformer_layers = self._transformer_layers()
            if len(transformer_layers) < self.unfrozen_backbone_layers:
                raise ValueError("SBERT does not contain enough transformer layers for this architecture")
            for layer in transformer_layers[-self.unfrozen_backbone_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True
            
        # Business story and offerings each produce 384 features: 384 * 2 = 768.
        sbert_out_dim = self.sbert.config.hidden_size
        concat_dim = sbert_out_dim * 2
        self.gate = nn.Linear(concat_dim, sbert_out_dim) if architecture == "F" else None
        classifier_input_dim = sbert_out_dim if architecture == "F" else concat_dim
        
        # Classification head
        layers = [
            nn.Linear(classifier_input_dim, hidden_size),
            nn.ReLU() if architecture == "A" else nn.GELU(),
        ]
        if architecture in ("C", "D", "E", "F"):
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
        if self.unfrozen_backbone_layers:
            for layer in self._transformer_layers()[-self.unfrozen_backbone_layers:]:
                layer.train(mode)
        return self

    def _transformer_layers(self):
        encoder = getattr(self.sbert, "encoder", None)
        layers = getattr(encoder, "layer", None)
        if layers is None:
            raise ValueError("SBERT backbone must expose transformer layers at encoder.layer")
        return layers

    def mean_pooling(self, model_output, attention_mask):
        """
        Mean Pooling - Take attention mask into account for correct averaging
        """
        token_embeddings = model_output[0] # First element of model_output contains all token embeddings
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def forward(self, story_input_ids, story_attention_mask,
                      services_input_ids, services_attention_mask):
        
        gradient_context = torch.enable_grad() if self.unfrozen_backbone_layers else torch.no_grad()
        with gradient_context:
            # 1. Business story embedding
            story_out = self.sbert(input_ids=story_input_ids, attention_mask=story_attention_mask)
            story_emb = self.mean_pooling(story_out, story_attention_mask)
            
            # 2. Services/products embedding
            serv_out = self.sbert(input_ids=services_input_ids, attention_mask=services_attention_mask)
            serv_emb = self.mean_pooling(serv_out, services_attention_mask)
        
        # Concatenate the two embeddings
        # Shape: (batch_size, concat_dim)
        concatenated = torch.cat((story_emb, serv_emb), dim=1)
        if self.gate is not None:
            gate = torch.sigmoid(self.gate(concatenated))
            concatenated = gate * story_emb + (1.0 - gate) * serv_emb
        
        # Pass through the classification hidden layers
        logits = self.classifier(concatenated)
        
        # A, D, E, and F return logits; B and C apply Sigmoid in the classification head.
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
