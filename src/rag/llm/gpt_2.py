from langchain_huggingface.llms import HuggingFacePipeline

def get_message_llm(message_input: str):
    hf = HuggingFacePipeline.from_model_id(
        model_id="gpt2",
        task="text-generation",
        pipeline_kwargs={"max_new_tokens": 10}
    )
    return hf.invoke(message_input)