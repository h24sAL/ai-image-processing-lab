import type { ImageInfo } from "../types";
import { formatBytes } from "../utils/pipeline";
import { toDataUrl } from "../api";

interface Props {
  previewBase64: string | null;
  info: ImageInfo | null;
  onUpload: (file: File) => void;
  busy?: boolean;
}

export function ImageUpload({ previewBase64, info, onUpload, busy }: Props) {
  return (
    <section className="panel">
      <header className="panel__header">
        <h2>Image Input</h2>
        <p>PNG / JPEG / JPG / BMP / WebP</p>
      </header>

      <label className="upload">
        <input
          type="file"
          accept=".png,.jpeg,.jpg,.bmp,.webp,image/png,image/jpeg,image/bmp,image/webp"
          disabled={busy}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) onUpload(file);
          }}
        />
        <span>{busy ? "Uploading…" : "画像を選択"}</span>
      </label>

      {previewBase64 && (
        <div className="preview">
          <img src={toDataUrl(previewBase64)} alt="Uploaded input" />
        </div>
      )}

      {info && (
        <dl className="meta">
          <div>
            <dt>Width</dt>
            <dd>{info.width}</dd>
          </div>
          <div>
            <dt>Height</dt>
            <dd>{info.height}</dd>
          </div>
          <div>
            <dt>Channels</dt>
            <dd>{info.channels}</dd>
          </div>
          <div>
            <dt>Color Space</dt>
            <dd>{info.color_space}</dd>
          </div>
          <div>
            <dt>File Size</dt>
            <dd>{formatBytes(info.file_size)}</dd>
          </div>
          <div>
            <dt>Bit Depth</dt>
            <dd>{info.bit_depth}</dd>
          </div>
        </dl>
      )}
    </section>
  );
}
