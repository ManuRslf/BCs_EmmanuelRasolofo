"""Encoder-decoder classifier: frozen DINOv2 features read by a trainable LLaMA."""

import torch
from torch import nn
from transformers import AutoModel, LlamaConfig, LlamaForCausalLM

NUM_CLASSES = 2


class CustomClassifier(nn.Module):
    """Binary classifier telling generated images from real ones.

    The model chains:
      - a frozen, pretrained DINOv2 encoder that turns an image into tokens;
      - an optional linear layer that maps these tokens to the LLaMA width;
      - a LLaMA decoder trained from scratch, which also reads learnable tokens
        appended to the sequence;
      - a linear layer that classifies the last output token.
    """

    def __init__(self, llama_config: LlamaConfig, dinov2_name: str,
                 additional_tokens: int, use_adapter: bool):
        """Build the model.

        Args:
            llama_config: architecture of the decoder.
            dinov2_name: Hugging Face identifier of the encoder.
            additional_tokens: number K of learnable tokens appended to the sequence.
            use_adapter: insert a linear layer between the encoder and the decoder.
        """
        super().__init__()
        hidden_size = llama_config.hidden_size
        self.additional_tokens = nn.Parameter(torch.randn(additional_tokens, hidden_size))

        self.encoder = AutoModel.from_pretrained(dinov2_name)
        self.encoder.requires_grad_(False)
        self.encoder.eval()

        self.adapter = (nn.Linear(self.encoder.config.hidden_size, hidden_size)
                        if use_adapter else nn.Identity())

        self.decoder = LlamaForCausalLM(llama_config)
        # no text is generated, so the hidden states are used directly
        self.decoder.lm_head = nn.Identity()

        self.classifier = nn.Linear(hidden_size, NUM_CLASSES)

    def embed(self, images: torch.Tensor) -> torch.Tensor:
        """Compute the representation of the last token.

        Args:
            images: batch of shape (B, 3, H, W).

        Returns:
            Tensor of shape (B, hidden_size). The decoder is causal, so the last
            token is the only one that has attended to the whole sequence.
        """
        # the encoder is frozen: skipping its graph saves memory
        with torch.no_grad():
            tokens = self.encoder(images)['last_hidden_state']  # (B, 1 + patches, encoder width)
        tokens = self.adapter(tokens)

        learned = self.additional_tokens.unsqueeze(0).repeat(tokens.size(0), 1, 1)
        sequence = torch.cat((tokens, learned), dim=1)  # (B, 1 + patches + K, hidden_size)
        return self.decoder(inputs_embeds=sequence)['logits'][:, -1]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Classify a batch of images.

        Args:
            images: batch of shape (B, 3, H, W).

        Returns:
            Logits of shape (B, 2), ordered as `configs.CLASS_NAMES`.
        """
        return self.classifier(self.embed(images))
