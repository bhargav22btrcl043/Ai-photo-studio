
import streamlit as st
from pathlib import Path
from PIL import Image
from sentence_transformers import SentenceTransformer

# Page configuration
st.set_page_config(
    page_title="AI Photo Search",
    page_icon="📸",
    layout="wide"
)

# Load AI model and image embeddings only once
@st.cache_resource
def load_search_engine():

    model = SentenceTransformer("clip-ViT-B-32")

    photo_folder = Path("photos")

    image_paths = sorted(
        list(photo_folder.glob("*.jpg")) +
        list(photo_folder.glob("*.jpeg")) +
        list(photo_folder.glob("*.png"))
    )

    images = [
        Image.open(path).convert("RGB")
        for path in image_paths
    ]

    image_embeddings = model.encode(
        images,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    return model, image_paths, image_embeddings


# Website heading
st.title("📸 AI Photo Search")
st.write("Search your photographs using natural language and AI.")

# Load model
with st.spinner("Loading AI model and photos..."):
    model, image_paths, image_embeddings = load_search_engine()

st.success(f"AI ready! {len(image_paths)} photos loaded.")

if not image_paths:
    st.warning("Please add JPG or PNG images to the photos folder.")
    st.stop()

# Search section
query = st.text_input(
    "What are you looking for?",
    placeholder="Example: An airplane flying in the sky"
)

top_k = st.slider(
    "Number of results",
    min_value=1,
    max_value=len(image_paths),
    value=min(5, len(image_paths))
)

if st.button("🔍 Search Photos"):

    if query.strip():

        with st.spinner("Searching your photos..."):

            query_embedding = model.encode(
                query,
                convert_to_tensor=True,
                normalize_embeddings=True
            )

            scores = image_embeddings @ query_embedding

            top_results = scores.argsort(
                descending=True
            )[:top_k]

        st.subheader("Search Results")

        columns = st.columns(3)

        for position, index in enumerate(top_results):

            i = index.item()

            image = Image.open(image_paths[i]).convert("RGB")

            with columns[position % 3]:

                st.image(
                    image,
                    caption=image_paths[i].name,
                    use_container_width=True
                )

                st.write(
                    f"Similarity: {scores[i].item():.3f}"
                )

    else:
        st.warning("Please enter a search description.")
