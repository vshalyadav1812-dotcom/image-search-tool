(() => {
  const KEY_NAME = "imageSearchApiKey";
  const protectedPaths = new Set(["/index", "/index/cancel", "/clear", "/status", "/search", "/search_image", "/image", "/models", "/registry/check", "/registry/repair"]);
  const nativeFetch = window.fetch.bind(window);
  const apiKey = () => sessionStorage.getItem(KEY_NAME) || "";

  window.fetch = (input, init = {}) => {
    const requestUrl = new URL(typeof input === "string" ? input : input.url, window.location.href);
    const headers = new Headers(init.headers || (input instanceof Request ? input.headers : undefined));
    if (requestUrl.origin === window.location.origin && protectedPaths.has(requestUrl.pathname)) {
      const key = apiKey();
      if (key) headers.set("X-API-Key", key);
      return nativeFetch(input, { ...init, headers });
    }
    return nativeFetch(input, init);
  };

  function addKeyPanel() {
    if (document.getElementById("api-key-panel")) return;
    const panel = document.createElement("section");
    panel.id = "api-key-panel";
    panel.style.cssText = "max-width:900px;margin:0 auto 24px;padding:16px;border:1px solid #64748b;border-radius:10px;background:#111827;color:#f8fafc;font-family:system-ui";
    panel.innerHTML = '<label for="api-key-input" style="display:block;margin-bottom:8px;font-weight:600">Local API key</label>' +
      '<div style="display:flex;gap:8px;flex-wrap:wrap"><input id="api-key-input" type="password" autocomplete="current-password" placeholder="Enter IMAGE_SEARCH_API_KEY" style="flex:1;min-width:220px;padding:10px;border-radius:6px;border:1px solid #64748b;background:#0f172a;color:white">' +
      '<button id="api-key-save" type="button" style="width:auto;padding:10px 16px">Connect</button></div>' +
      '<p id="api-key-message" role="status" style="margin-top:8px;font-size:.9rem">Key is kept in this tab session only.</p>';
    (document.querySelector(".container") || document.body).prepend(panel);
    const input = panel.querySelector("#api-key-input");
    const message = panel.querySelector("#api-key-message");
    input.value = apiKey();
    panel.querySelector("#api-key-save").addEventListener("click", async () => {
      const value = input.value.trim();
      if (!value) {
        message.textContent = "Enter the API key configured on the server.";
        return;
      }
      try {
        const response = await nativeFetch("/status", { headers: { "X-API-Key": value } });
        if (!response.ok) {
          message.textContent = response.status === 503
            ? "Server authentication is not configured. Set IMAGE_SEARCH_API_KEY and restart."
            : "Authentication failed. Check the key and try again.";
          return;
        }
        sessionStorage.setItem(KEY_NAME, value);
        message.textContent = "Connected. API requests are authenticated.";
        window.dispatchEvent(new CustomEvent("image-search-authenticated"));
      } catch (_) {
        message.textContent = "Could not connect to the server.";
      }
    });
  }

  function showImageError(img, reason) {
    img.alt = reason;
    img.title = reason;
    if (img.getAttribute("src")?.startsWith("/image")) {
      img.removeAttribute("src");
    }
    img.style.display = "none";

    const parent = img.parentElement;
    if (!parent) return;
    let box = img.nextElementSibling;
    if (!box || !box.classList.contains("auth-image-error")) {
      box = document.createElement("div");
      box.className = "auth-image-error";
      box.style.cssText = "padding:16px 14px;min-height:96px;display:flex;align-items:center;justify-content:center;text-align:center;font-size:0.82rem;line-height:1.4;color:#fca5a5;background:rgba(127,29,29,0.22);border-bottom:1px solid rgba(255,255,255,0.1);word-break:break-word;";
      img.insertAdjacentElement("afterend", box);
    }
    box.textContent = reason;
  }

  function clearImageError(img) {
    img.style.display = "";
    img.removeAttribute("title");
    const next = img.nextElementSibling;
    if (next && next.classList.contains("auth-image-error")) {
      next.remove();
    }
  }

  async function protectImage(img) {
    const rawSrc = img.dataset.authSrc || img.getAttribute("src") || "";
    if (img.dataset.authLoading || !rawSrc) return;
    const url = new URL(rawSrc, window.location.href);
    if (url.origin !== window.location.origin || url.pathname !== "/image") return;

    const canonicalUrl = url.pathname + url.search;
    if (img.dataset.authLoadedUrl === canonicalUrl && img.src.startsWith("blob:")) return;

    img.dataset.authSrc = canonicalUrl;
    img.dataset.authLoading = "1";
    try {
      const response = await nativeFetch(url, { headers: { "X-API-Key": apiKey() } });
      if (!response.ok) {
        let detail = "";
        try {
          const payload = await response.json();
          if (payload && typeof payload.detail === "string") detail = payload.detail;
        } catch (_) {}

        const reason = response.status === 401
          ? "Enter API key to view this image"
          : (detail ? `${response.status}: ${detail}` : "Image unavailable");

        showImageError(img, reason);
        window.dispatchEvent(new CustomEvent("image-search-image-error", {
          detail: { status: response.status, message: reason, path: url.searchParams.get("path") || "" }
        }));
        return;
      }

      if (img.dataset.authBlobUrl) {
        URL.revokeObjectURL(img.dataset.authBlobUrl);
      }
      const blobUrl = URL.createObjectURL(await response.blob());
      clearImageError(img);
      img.dataset.authBlobUrl = blobUrl;
      img.dataset.authLoadedUrl = canonicalUrl;
      img.src = blobUrl;
    } catch (_) {
      showImageError(img, "Image unavailable (network error)");
    } finally {
      delete img.dataset.authLoading;
    }
  }

  function watchImages() {
    document.querySelectorAll('img[src^="/image"], img[data-auth-src^="/image"]').forEach(protectImage);
    new MutationObserver(records => records.forEach(record => {
      if (record.type === "attributes" && record.target instanceof HTMLImageElement) protectImage(record.target);
      for (const node of record.addedNodes || []) {
        if (node instanceof HTMLImageElement) protectImage(node);
        if (node.querySelectorAll) node.querySelectorAll("img").forEach(protectImage);
      }
    })).observe(document.body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["src", "data-auth-src"]
    });
    window.addEventListener("image-search-authenticated", () => {
      document.querySelectorAll('img[data-auth-src^="/image"], img[src^="/image"]').forEach(img => {
        delete img.dataset.authLoadedUrl;
        protectImage(img);
      });
    });
    window.addEventListener("beforeunload", () => {
      document.querySelectorAll("img[data-auth-blob-url]").forEach(img => URL.revokeObjectURL(img.dataset.authBlobUrl));
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => { addKeyPanel(); watchImages(); });
  } else {
    addKeyPanel();
    watchImages();
  }
})();
