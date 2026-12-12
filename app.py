
import streamlit as st
from pathlib import Path
from PIL import Image
import uuid
from sentence_transformers import SentenceTransformer

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Photo Search Studio",
    page_icon="📸",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: #101014;
    color: #F5F3FF;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
}

h1, h2, h3, p, label {
    color: #F5F3FF !important;
}

.hero {
    background: linear-gradient(120deg, #251442, #151520);
    padding: 32px;
    border-radius: 20px;
    border: 1px solid #49316E;
    margin-bottom: 25px;
}

.hero p {
    color: #C4B5FD !important;
}

div.stButton > button {
    background: linear-gradient(90deg, #7C3AED, #A855F7);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 10px 24px;
    width: 100%;
}

div.stButton > button:hover {
    border: 1px solid #C4B5FD;
    color: white;
}

[data-testid="stImage"] {
    border-radius: 14px;
    overflow: hidden;
}

.result-card {
    background: #1B1B25;
    padding: 12px;
    border-radius: 12px;
    border: 1px solid #343044;
    margin-bottom: 8px;
}

[data-testid="stTextInput"] input {
    background: #1B1B25;
    color: white;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD AI ENGINE ----------------

@st.cache_resource
def load_search_engine():

    model = SentenceTransformer("clip-ViT-B-32")

    folder = Path("photos")

    paths = sorted(
        list(folder.glob("*.jpg")) +
        list(folder.glob("*.jpeg")) +
        list(folder.glob("*.png"))
    )

    images = [
        Image.open(path).convert("RGB")
        for path in paths
    ]

    embeddings = model.encode(
        images,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    return model, paths, embeddings


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>📸 AI Photo Search Studio</h1>
    <p>Discover your photographs using natural language
    and artificial intelligence.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- INITIALIZE ----------------

with st.spinner("Initializing AI engine..."):
    model, paths, embeddings = load_search_engine()

if not paths:
    st.warning("Add JPG or PNG images to your photos folder.")
    st.stop()

st.success(f"AI Engine Ready · {len(paths)} photos indexed")


# ---------------- UPLOAD YOUR PHOTOS ----------------

st.markdown("---")
st.subheader("📤 Upload Your Own Photos")

st.write(
    "Upload photographs to add them to your AI search collection."
)

uploaded_files = st.file_uploader(
    "Choose your photographs",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if st.button("➕ Add Photos", disabled=not uploaded_files):

    photo_folder = Path("photos")
    photo_folder.mkdir(exist_ok=True)

    saved_count = 0

    for uploaded_file in uploaded_files:

        extension = Path(uploaded_file.name).suffix.lower()

        unique_name = f"{uuid.uuid4().hex}{extension}"

        save_path = photo_folder / unique_name

        try:
            # Verify that the uploaded file is a valid image
            image = Image.open(uploaded_file)
            image.verify()

            # Save the original uploaded image
            uploaded_file.seek(0)

            with open(save_path, "wb") as file:
                file.write(uploaded_file.getvalue())

            saved_count += 1

        except Exception:
            st.warning(
                f"Could not upload {uploaded_file.name}. "
                "Please choose a valid image."
            )

    if saved_count > 0:

        # Remove cached old image embeddings
        load_search_engine.clear()

        st.success(f"Successfully added {saved_count} photos!")

        st.rerun()


# ---------------- SEARCH HISTORY ----------------

if "search_history" not in st.session_state:
    st.session_state.search_history = []


# ---------------- HISTORY DISPLAY ----------------

with st.expander("🕘 View Search History"):

    if st.session_state.search_history:

        if st.button("🗑️ Clear History"):
            st.session_state.search_history = []
            st.rerun()

        for i, previous_query in enumerate(
            st.session_state.search_history
        ):

            if st.button(
                f"🔍 {previous_query}",
                key=f"history_{i}"
            ):
                st.session_state.search_query = previous_query

    else:
        st.info("No previous searches yet.")




# ---------------- SEARCH SECTION ----------------

st.subheader("Find your photos")

query = st.text_input(
    "Describe the photograph you want",
    placeholder="Example: A dog playing in a green park",
    key="search_query"
)
col1, col2 = st.columns(2)

with col1:
    top_k = st.slider(
        "Number of results",
        1,
        len(paths),
        min(3, len(paths))
    )

with col2:
    threshold = st.slider(
        "Minimum similarity",
        min_value=0.00,
        max_value=0.50,
        value=0.15,
        step=0.01
    )

search_clicked = st.button("🔍 Search Photos")

# ---------------- SMART SEARCH ----------------

if search_clicked:

    if not query.strip():
        st.warning("Please enter a search description.")

    else:
                # Save search history
        if query in st.session_state.search_history:
            st.session_state.search_history.remove(query)

        st.session_state.search_history.insert(0, query)

        # Keep only the latest 10 searches
        st.session_state.search_history = (
            st.session_state.search_history[:10]
        )

        with st.spinner("AI is analyzing your photographs..."):

            query_vector = model.encode(
                query,
                convert_to_tensor=True,
                normalize_embeddings=True
            )

            # Compare text embedding with image embeddings
            scores = embeddings @ query_vector

            # Rank all images from highest to lowest similarity
            ranked_indices = scores.argsort(
                descending=True
            )

            # Keep only images above the threshold
            filtered_indices = [
                index.item()
                for index in ranked_indices
                if scores[index].item() >= threshold
            ]

            # Select the requested number of results
            selected_indices = filtered_indices[:top_k]

        st.markdown("---")
        st.subheader("🎯 Smart Search Results")

        st.write(
            f"Found {len(filtered_indices)} matching photos "
            f"above similarity threshold {threshold:.2f}."
        )

        if not selected_indices:

            st.warning(
                "No matching photographs found. "
                "Try a lower similarity threshold or another description."
            )

        else:

            cols = st.columns(3)

            for position, i in enumerate(selected_indices):

                image = Image.open(paths[i]).convert("RGB")
                score = scores[i].item()

                with cols[position % 3]:

                    st.image(
                        image,
                        use_container_width=True
                    )

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <strong>{paths[i].name}</strong><br>
                            <span style="color:#C4B5FD">
                            Similarity: {score:.3f}
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

else:

    st.info("Enter a description and click Search Photos.")

    st.markdown("### Your photo collection")

    preview_cols = st.columns(4)

    for position, path in enumerate(paths):

        with preview_cols[position % 4]:

            st.image(
                Image.open(path).convert("RGB"),
                caption=path.name,
                use_container_width=True
            )



# ---------------- FOOTER ----------------

st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#A78BFA'>"
    "AI Photo Search Studio · Powered by CLIP"
    "</p>",
    unsafe_allow_html=True
)
