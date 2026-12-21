from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter


text = """Artificial Intelligence is transforming the way people interact with technology. Modern AI systems can understand human language, generate meaningful responses, analyse large amounts of data, and solve complex problems. Machine learning is one of the most important branches of AI, where computers learn patterns from data instead of following only predefined instructions. Deep learning takes this concept further by using neural networks with multiple layers to identify complicated patterns in images, audio, and text.

Cloud computing has also changed the technology industry. It allows developers to store data, run applications, and access computing resources over the internet without maintaining expensive physical servers. Popular cloud platforms provide services such as virtual machines, databases, object storage, and serverless computing. These services help businesses scale their applications according to user demand.

In the healthcare industry, technology is improving patient care and medical research. Doctors can use AI-powered systems to analyse medical images, identify potential health risks, and organise patient records. Researchers are also using computational models to study diseases and discover new treatments. However, technology should support medical professionals rather than completely replace their judgement.

Cybersecurity is another important area in the digital world. As more personal and business information moves online, protecting sensitive data becomes increasingly important. Encryption, authentication, firewalls, and regular security updates help protect computer systems from unauthorised access. Organisations must also educate employees about suspicious emails and online threats.

Education is changing because of digital learning platforms. Students can access online courses, interactive lessons, virtual classrooms, and educational resources from almost anywhere. Artificial Intelligence can also help students understand difficult concepts by providing explanations and personalised learning support. The future of education will likely combine traditional teaching methods with modern digital technologies."""


# ========================== fixed sized chunking ================

fixed = CharacterTextSplitter(
    separator = "",
    chunk_size = 100,
    chunk_overlap = 0 
)

# for i ,chunks in enumerate(fixed.split_text(text),1):
#     print("\n chunk : ",i)
#     print(chunks)


# ========================== PARAGRAPH  chunking ================

fixed = CharacterTextSplitter(
    separator = "\n",
    chunk_size = 100,
    chunk_overlap = 0 
)  
# for i ,chunks in enumerate(fixed.split_text(text),1):
#     print("\n chunk : ",i)
#     print(chunks)  
    

fixed = RecursiveCharacterTextSplitter(
    chunk_size = 100,
    chunk_overlap = 20 
)  
for i ,chunks in enumerate(fixed.split_text(text),1):
    print("\n chunk : ",i)
    print(chunks)  
    
    