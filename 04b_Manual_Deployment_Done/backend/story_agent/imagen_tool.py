import asyncio
import base64
import json
import os
import tempfile
import uuid
from datetime import datetime
from typing import Any, Dict

from google import genai
from google.genai import types
from google.adk.tools import BaseTool
from google.cloud import storage
from google.oauth2 import service_account


class ImagenTool(BaseTool):
    """Generates children's book illustrations with Gemini Nano Banana 3 and uploads them to GCS."""

    def __init__(self, project_id: str = None, location: str = "global"):
        super().__init__(
            name="generate_image",
            description="Generate cartoon-style children's book illustrations using Gemini Nano Banana 3 with automatic GCS bucket storage.",
        )
        self._project_id = (
            project_id
            or os.getenv("GOOGLE_CLOUD_PROJECT")
            or os.getenv("GOOGLE_CLOUD_PROJECT_ID")
        )
        # Nano Banana 3 requiere el extremo global
        self._location = "global"
        self._bucket_name = os.getenv("GENMEDIA_BUCKET")
        self._model_id = "gemini-nano-banana-3"

        if not self._project_id:
            raise ValueError(
                "Google Cloud Project ID not configured. Set GOOGLE_CLOUD_PROJECT or GOOGLE_CLOUD_PROJECT_ID."
            )

        # Cliente moderno google-genai en Vertex AI / Gemini Platform
        self._client = genai.Client(
            vertexai=True,
            project=self._project_id,
            location=self._location,
        )

        # Cliente de Google Cloud Storage
        self._storage_client = None
        if self._bucket_name:
            try:
                creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
                if creds_path and os.path.exists(creds_path):
                    credentials = service_account.Credentials.from_service_account_file(creds_path)
                    self._storage_client = storage.Client(
                        credentials=credentials, project=self._project_id
                    )
                else:
                    self._storage_client = storage.Client(project=self._project_id)
                print(f"✅ GCS client initialized for bucket: {self._bucket_name}")
            except Exception as e:
                print(f"⚠️ Failed to initialize GCS client: {e}")
                self._storage_client = None

    def get_json_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Detailed text description of the image to generate",
                },
                "negative_prompt": {
                    "type": "string",
                    "description": "What to avoid in the image (optional)",
                    "default": "photorealistic, realistic, blurry, low quality, watermark, text overlay",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Aspect ratio (e.g., 1:1, 16:9, 4:3)",
                    "default": "1:1",
                },
                "number_of_images": {
                    "type": "integer",
                    "description": "Number of images to generate",
                    "default": 1,
                },
            },
            "required": ["prompt"],
        }

    def _generate_single_image_bytes(self, prompt: str, aspect_ratio: str) -> bytes:
        import time
        models_to_try = [self._model_id, self._model_id, "gemini-3.1-flash-image"]
        last_error = None
        for attempt, model_name in enumerate(models_to_try):
            try:
                response = self._client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                        image_config=types.ImageConfig(aspect_ratio=aspect_ratio),
                    ),
                )
                for candidate in response.candidates or []:
                    for part in candidate.content.parts or []:
                        if getattr(part, "inline_data", None) and part.inline_data.data:
                            return part.inline_data.data
            except Exception as e:
                last_error = e
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    wait_s = 6 * (attempt + 1)
                    print(f"⏳ Rate limit en {model_name}, esperando {wait_s}s antes de reintentar...")
                    time.sleep(wait_s)
                    continue
                raise
        raise RuntimeError(f"Image generation failed after retries: {last_error}")

    async def run(
        self,
        prompt: str,
        negative_prompt: str = "photorealistic, blurry, low quality, watermark, text overlay",
        aspect_ratio: str = "1:1",
        number_of_images: int = 1,
        **kwargs,
    ) -> str:
        try:
            full_prompt = prompt
            if negative_prompt:
                full_prompt = f"{prompt}. Avoid: {negative_prompt}."

            image_results = []
            for i in range(max(1, int(number_of_images))):
                try:
                    img_bytes = await asyncio.to_thread(
                        self._generate_single_image_bytes, full_prompt, aspect_ratio
                    )

                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                        tmp.write(img_bytes)
                        temp_path = tmp.name

                    try:
                        if self._storage_client and self._bucket_name:
                            gcs_url = self._upload_to_bucket(temp_path, prompt, i)
                            image_results.append(
                                {
                                    "index": i,
                                    "gcs_url": gcs_url,
                                    "stored_in_bucket": True,
                                }
                            )
                        else:
                            b64_data = base64.b64encode(img_bytes).decode("utf-8")
                            image_results.append(
                                {
                                    "index": i,
                                    "base64": b64_data,
                                    "stored_in_bucket": False,
                                }
                            )
                    finally:
                        if os.path.exists(temp_path):
                            os.unlink(temp_path)

                except Exception as e:
                    image_results.append({"index": i, "error": f"Failed to process image: {str(e)}"})

            bucket_uploads = sum(1 for r in image_results if r.get("stored_in_bucket", False))
            result = {
                "success": any("gcs_url" in r or "base64" in r for r in image_results),
                "model": self._model_id,
                "images_generated": len(image_results),
                "images_in_bucket": bucket_uploads,
                "bucket_name": self._bucket_name if self._storage_client else None,
                "token_safe": bucket_uploads > 0,
                "images": image_results,
            }
            return json.dumps(result, ensure_ascii=False)

        except Exception as e:
            return json.dumps({"success": False, "error": f"Image generation failed: {str(e)}"})

    async def run_async(self, *, args: Dict[str, Any], tool_context: Any) -> str:
        return await self.run(**args)

    def _upload_to_bucket(self, local_path: str, prompt: str, index: int) -> str:
        if not self._storage_client or not self._bucket_name:
            raise Exception("GCS client or bucket not configured")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = str(uuid.uuid4())[:8]
        safe_prompt = "".join(c for c in prompt[:30] if c.isalnum() or c in (" ", "-", "_")).rstrip()
        safe_prompt = safe_prompt.replace(" ", "_") or "scene"

        blob_name = f"generated_images/{timestamp}_{safe_prompt}_{index}_{unique_id}.png"
        bucket = self._storage_client.bucket(self._bucket_name)
        blob = bucket.blob(blob_name)

        with open(local_path, "rb") as image_file:
            blob.upload_from_file(image_file, content_type="image/png")

        try:
            blob.make_public()
            return blob.public_url
        except Exception:
            # Si el bucket usa Uniform Bucket-Level Access, devolvemos la URL pública directa
            return f"https://storage.googleapis.com/{self._bucket_name}/{blob_name}"
