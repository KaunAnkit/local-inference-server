import time
import psutil
import os

from inference_server.scheduler.scheduler import Scheduler
from inference_server.cache.block_manager import BlockManager
from inference_server.scheduler.request import Request
from inference_server.generation.generator import Generator

from inference_server.model.hf_model import HFModel
from inference_server.sampler.sampler import Sampler
from inference_server.tokenizer.hf_tokenizer import HFTokenizer


tokenizer = HFTokenizer()
model = HFModel()
sampler = Sampler()

generator = Generator(tokenizer, model, sampler)

scheduler = Scheduler(BlockManager(num_blocks=10))

request = Request(
    id=1,
    prompt="Explain what a Large Language Model is.",
    max_new_tokens=100,
)

scheduler.add(request)
generator.initialize(request)

process = psutil.Process(os.getpid())

scheduler.step(generator)


generated_tokens = 0
tick = 0

start = time.perf_counter()
first_token = None

while scheduler.has_requests():

    tick += 1

    tokens = scheduler.step(generator)
    
    if tokens and first_token is None:
        first_token = time.perf_counter()

    generated_tokens += len(tokens)

end = time.perf_counter()



ttft = first_token - start

decode_time = end - first_token

latency = end - start

tps = generated_tokens / decode_time

memory = process.memory_info().rss / (1024 * 1024)

print("\n========== BENCHMARK ==========")
print(f"Prompt               : {request.prompt}")
print(f"Generated Tokens     : {generated_tokens}")
print(f"Scheduler Steps      : {tick}")
print()
print(f"TTFT                 : {ttft:.3f} sec")
print(f"Decode Time          : {decode_time:.3f} sec")
print(f"Latency              : {latency:.3f} sec")
print(f"Tokens/sec           : {tps:.2f}")
print(f"RAM                  : {memory:.2f} MB")
print("===============================")