# loads pretrained hugging face model and generates response for the given prompts

import torch
from transformers import ( AutoTokenizer,AutoModelForCausalLM,set_seed)

class HuggingFaceModel:

    def __init__(self, config):

        self.config = config
        self.model_name = config["model_name"]
        
        set_seed(config["seed"])

        if not torch.cuda.is_available():
            raise RuntimeError(
                "GPU is not available."
                "Enable GPU in Google Colab."
            )
        print("GPU: ",torch.cuda.get_device_name(0))
        print("Loading model:", self.model_name)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            revision=config.get("revision",None)
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            revision=config.get("revision",None),
            torch_dtype=torch.float16,
            device_map="auto"
        )

        self.model.eval()

        if not self.tokenizer.chat_template:
            raise ValueError("The selected model must support a chat template.")

        self.revision = getattr(self.model.config,"_commit_hash",None)
        print("Model loaded successfully.")

    def generate(self,prompt):
        messages = [{"role":"user","content":prompt}]
        formatted_prompt = (self.tokenizer.apply_chat_template(messages,tokenize=False, add_generation_prompt=True))
        inputs = self.tokenizer(formatted_prompt,return_tensors="pt",add_special_tokens=False)
        input_length = inputs["input_ids"].shape[1]

        if input_length > self.config["max_input_tokens"]:
            raise ValueError(f"Input contains {input_length} tokens and exceeds the configured limit.")
        inputs = inputs.to(self.model.device)
        generation_settings = dict(self.config["generation"])

        generation_settings["pad_token_id"] = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                **generation_settings
            )

        generated_ids = output_ids[0,input_length:]
        answer = self.tokenizer.decode(generated_ids,skip_special_tokens=True)
        return answer.strip()

def create_model(config):

    backend = config["backend"]
    if backend == "huggingface":
        return HuggingFaceModel(config)
    raise ValueError(f"Unsupported model backend: {backend}")
