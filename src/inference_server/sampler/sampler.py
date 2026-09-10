
import torch

class Sampler:

    def sample(
        self,
        logits,
        generated_tokens,
        temperature=0.5,
        top_k=50,
        top_p=0.9,
        penalty=1,
    ):

        if penalty > 1:
            logits = self.apply_repetition_penalty(
                logits,
                generated_tokens,
                penalty
            )

        logits = self.apply_temperature(logits, temperature)

        if top_k is not None:
            top_logits, top_indices = self.top_k(logits, top_k)
        else:
            top_logits = logits
            top_indices = torch.arange(
                len(logits),
                device=logits.device
            )

        probabilities = self.softmax(top_logits)

        if top_p is not None:
            top_p_probs, top_p_indices = self.top_p(
                probabilities,
                top_indices,
                top_p
            )
        else:
            top_p_probs = probabilities
            top_p_indices = top_indices

        top_p_probs = top_p_probs / top_p_probs.sum()

        next_idx = torch.multinomial(
            top_p_probs,
            num_samples=1
        )

        return top_p_indices[next_idx.item()].item()

    def softmax(self, logits):

        return torch.softmax(logits, dim=-1)


    def apply_temperature(self,logits,temperature):

        if temperature <= 0:

            raise ValueError("temperature must be greater than 0")

        return logits / temperature
        

    def top_k(self, logits, k):

        top_logits, top_indices = torch.topk(logits, k)

        return top_logits, top_indices


    def top_p(self, probs, indices, p):

        sorted_probs, order = torch.sort(
            probs,
            descending=True
        )

        sorted_indices = indices[order]

        cumulative = torch.cumsum(sorted_probs, dim=-1)

        mask = cumulative <= p
        mask[1:] = mask[:-1].clone()
        mask[0] = True

        return (
            sorted_probs[mask],
            sorted_indices[mask]
        )


    def apply_repetition_penalty(
            self,
            logits,
            generated_tokens,
            penalty
    ):
        if penalty < 1:
            raise ValueError("The value should be greater >= 1")

        logits= logits.clone()
        
        if generated_tokens:
            indices = torch.tensor(
                generated_tokens,
                device=logits.device,
                dtype=torch.long,
            )
            logits[indices] /= penalty

        return logits