import { useEffect, useState } from "react";
import type { ImageInfo } from "../types";
import { formatBytes } from "../utils/pipeline";
import { toDataUrl } from "../api";

interface Props {
  previewBase64: string | null;
  info: ImageInfo | null;
  /** May be async; ImageUpload awaits it so the Uploading label always clears. */
  onUpload: (file: File) => void | Promise<void>;
  /** Global app busy (pipeline / optimize / etc). Does not drive the Uploading label. */
  busy?: boolean;
}

export function ImageUpload({ previewBase64, info, onUpload, busy }: Props) {
  const [uploading, setUploading] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);

  useEffect(() => {
    if (!uploading) {
      setElapsedSec(0);
      return;
    }
    setElapsedSec(0);
    const started = Date.now();
    const id = window.setInterval(() => {
      setElapsedSec(Math.floor((Date.now() - started) / 1000));
    }, 250);
    return () => window.clearInterval(id);
  }, [uploading]);

  const uploadLabel = uploading
    ? elapsedSec > 0
      ? `Uploading… ${elapsedSec}s`
      : "Uploading…"
    : "画像を選択";

  const inputDisabled = uploading || !!busy;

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
          disabled={inputDisabled}
          onChange={(e) => {
            const input = e.currentTarget;
            const file = input.files?.[0];
            // Reset so selecting the same file again re-fires change.
            input.value = "";
            if (!file) return;
            void (async () => {
              setUploading(true);
              try {
                await onUpload(file);
              } finally {
                setUploading(false);
              }
            })();
          }}
        />
        <span>{uploadLabel}</span>
      </label>

      {previewBase64 ? (
        <div className="preview">
          <img src={toDataUrl(previewBase64)} alt="Uploaded input" />
        </div>
      ) : null}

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
