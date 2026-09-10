
from transformers import AutoModelForCausalLM
import torch

class HFModel:

    def __init__(self, model_name="HuggingFaceTB/SmolLM2-135M"):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32
        )

        self.model.to(self.device)
        self.model.eval()

    def forward(self, encoded, past_key_values=None):

        if isinstance(encoded[0], list):
            encoded = torch.tensor(encoded, device=self.device)
        else:
            encoded = torch.tensor([encoded], device=self.device)

        with torch.inference_mode():
            output = self.model(
                encoded,
                past_key_values=past_key_values,
                use_cache=True,
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        return (
            output.logits[:, -1, :],
            output.past_key_values,
        )

    

    

