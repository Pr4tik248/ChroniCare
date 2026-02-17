import os
import chromadb
from typing import List, Dict
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_chroma import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv

# Load env
load_dotenv()

# --- SYSTEM PROMPTS (DEFINED BY YOU) ---
TOT_GENERATOR_PROMPT = """
You are a Senior Chronic Care Specialist. Based on the patient context and medical guidelines provided, 
explore 3 distinct reasoning paths:
1. Standard Clinical Path: Follow gold-standard guidelines (e.g., ADA, ACC).
2. Alternative/Lifestyle Path: Focus on nutrition, sleep, and non-pharmacological interventions.
3. Risk-Averse Path: Focus on contraindications and minimizing side effects.

Provide a brief rationale for each.
"""

REFLEXION_CRITIC_PROMPT = """
You are a Medical Auditor. Review the proposed treatment paths for safety and personalization.
Check for:
- Drug-drug interactions based on the patient's current list.
- Conflict with historical allergies or adverse reactions.
- Adherence to the latest clinical trials.

If the paths are safe, respond with 'STATUS: APPROVED' followed by a final consolidated plan.
If there are risks, respond with 'STATUS: REFINE' and explain why.
"""

# --- 1. THE HIPPOCAMPUS (GEMINI MEMORY) ---
class MedicalMemory:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="./medical_db") 
        self.embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        self.db = Chroma(
            client=self.client,
            collection_name="chronic_care_guidelines_gemini_3072",
            embedding_function=self.embeddings
        )

    def ingest_guidelines(self, texts: List[str]):
        """Ingests medical guidelines into vector memory."""
        docs = [Document(page_content=t) for t in texts]
        self.db.add_documents(docs)
        print(f"✅ Ingested {len(texts)} medical snippets via Gemini Embeddings.")

    def retrieve(self, query: str, k=3) -> str:
        docs = self.db.similarity_search(query, k=k)
        return "\n".join([d.page_content for d in docs])

# --- 2. THE CORTEX (TREE OF THOUGHT) ---
class TreeOfThoughtReasoning:
    def __init__(self, llm):
        self.llm = llm

    def generate_thoughts(self, profile_str: str, context: str, problem: str) -> str:
        """
        Generates the 3 distinct paths using your specific ToT Prompt.
        """
        # We combine your system prompt with the dynamic data
        full_prompt = f"""
        {TOT_GENERATOR_PROMPT}

        --- DATA ---
        Patient Profile: {profile_str}
        Relevant Guidelines (RAG): {context}
        Patient Query: {problem}
        """
        
        response = self.llm.invoke([HumanMessage(content=full_prompt)])
        return response.content

# --- 3. THE FRONTAL LOBE (REFLEXION) ---
class ReflexionAgent:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.1,
            convert_system_message_to_human=True
        )
        self.memory = MedicalMemory()
        self.tot = TreeOfThoughtReasoning(self.llm)

    def solve(self, patient_data, user_query):
        # A. Contextualize (RAG)
        print("🔍 Searching medical guidelines...")
        context = self.memory.retrieve(user_query)
        profile_str = str(patient_data.dict())

        # B. Tree of Thought (Generate)
        print("🧠 Generating 3 distinct clinical paths...")
        # Note: We now treat the ToT output as a single block of reasoning containing the 3 paths
        reasoning_block = self.tot.generate_thoughts(profile_str, context, user_query)

        # C. Reflexion Loop (Critique & Refine)
        print("🛡️ Running Medical Auditor (Reflexion)...")
        
        critique_prompt = f"""
        {REFLEXION_CRITIC_PROMPT}
        
        --- INPUT TO REVIEW ---
        Patient Profile: {profile_str}
        Proposed Reasoning Paths:
        {reasoning_block}
        """

        critique_response = self.llm.invoke([HumanMessage(content=critique_prompt)]).content

        # D. Logic Gate: Approved or Refine?
        final_output = ""
        
        if "STATUS: APPROVED" in critique_response:
            print("✅ Plan Approved.")
            # We strip the status tag to just show the plan to the user
            final_output = critique_response.replace("STATUS: APPROVED", "").strip()
        else:
            print("⚠️ Risks detected. Refining plan...")
            # If rejected, we ask Gemini to fix it based on its own critique
            fix_prompt = f"""
            The Medical Auditor returned: {critique_response}
            
            Please rewrite the final care plan to address these risks explicitly. 
            Ensure the final output is safe and actionable.
            """
            final_output = self.llm.invoke([HumanMessage(content=fix_prompt)]).content

        return final_output