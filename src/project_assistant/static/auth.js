const MSAL_CDN_URL =
  "https://cdn.jsdelivr.net/npm/@azure/msal-browser@3/lib/msal-browser.min.js";

function loadScript(src) {
  return new Promise((resolve, reject) => {
    if (window.msal) {
      resolve();
      return;
    }
    const script = document.createElement("script");
    script.src = src;
    script.async = true;
    script.onload = () => resolve();
    script.onerror = () => reject(new Error("MSAL.js konnte nicht geladen werden."));
    document.head.append(script);
  });
}

export async function initAuth() {
  const res = await fetch("/auth/config");
  if (!res.ok) {
    throw new Error(`Auth-Konfiguration fehlgeschlagen (HTTP ${res.status})`);
  }
  const config = await res.json();

  if (config.auth_mode === "demo") {
    return {
      mode: "demo",
      config,
      async getAuthHeaders(demoRole) {
        return { "X-Demo-Role": demoRole };
      },
      async fetchProfile(demoRole) {
        return checkMe({ "X-Demo-Role": demoRole });
      },
    };
  }

  // Local Mock OIDC mode: real RS256 JWTs minted by scripts/mock_oidc.py.
  if (config.dev_token_url) {
    let devToken = null;

    return {
      mode: "mock_oidc",
      config,
      async selectPersona(persona) {
        if (!persona) {
          devToken = null;
          return { ok: false, status: 401, user: null, detail: "Abgemeldet" };
        }
        const tokenRes = await fetch(config.dev_token_url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ persona }),
        });
        if (!tokenRes.ok) {
          devToken = null;
          throw new Error(
            `Mock-OIDC Token-Fehler (HTTP ${tokenRes.status}). Läuft scripts/mock_oidc.py?`
          );
        }
        const data = await tokenRes.json();
        devToken = data.access_token;
        return checkMe({ Authorization: `Bearer ${devToken}` });
      },
      async getAuthHeaders() {
        return devToken ? { Authorization: `Bearer ${devToken}` } : {};
      },
      async fetchProfile() {
        if (!devToken) {
          return { ok: false, status: 401, user: null, detail: "Abgemeldet" };
        }
        return checkMe({ Authorization: `Bearer ${devToken}` });
      },
    };
  }

  // Real Microsoft Entra ID mode: OAuth 2.0 Authorization Code + PKCE via MSAL.js.
  await loadScript(MSAL_CDN_URL);

  const msalInstance = new window.msal.PublicClientApplication({
    auth: {
      clientId: config.client_id,
      authority: `https://login.microsoftonline.com/${config.tenant_id}`,
      redirectUri: window.location.origin,
    },
    cache: {
      cacheLocation: "sessionStorage",
    },
  });

  if (typeof msalInstance.initialize === "function") {
    await msalInstance.initialize();
  }
  await msalInstance.handleRedirectPromise();

  const accounts = msalInstance.getAllAccounts();
  if (accounts.length > 0) {
    msalInstance.setActiveAccount(accounts[0]);
  }

  const tokenRequest = { scopes: [config.api_scope] };

  async function acquireAccessToken({ interactive = false } = {}) {
    const account = msalInstance.getActiveAccount();
    if (!account) return null;

    try {
      const result = await msalInstance.acquireTokenSilent({
        ...tokenRequest,
        account,
      });
      return result.accessToken;
    } catch (err) {
      const isInteractionRequired =
        err instanceof window.msal.InteractionRequiredAuthError ||
        err?.name === "InteractionRequiredAuthError";
      if (interactive && isInteractionRequired) {
        const result = await msalInstance.acquireTokenPopup({
          ...tokenRequest,
          account,
        });
        return result.accessToken;
      }
      throw err;
    }
  }

  return {
    mode: "msal",
    config,
    isSignedIn() {
      return Boolean(msalInstance.getActiveAccount());
    },
    getAccountName() {
      const acc = msalInstance.getActiveAccount();
      return acc?.name || acc?.username || "";
    },
    async login() {
      const result = await msalInstance.loginPopup(tokenRequest);
      msalInstance.setActiveAccount(result.account);
      const token = await acquireAccessToken({ interactive: true });
      return checkMe(token ? { Authorization: `Bearer ${token}` } : {});
    },
    async logout() {
      const account = msalInstance.getActiveAccount();
      msalInstance.setActiveAccount(null);
      if (account) {
        await msalInstance.logoutPopup({ account });
      }
    },
    async getAuthHeaders() {
      const token = await acquireAccessToken({ interactive: true });
      return token ? { Authorization: `Bearer ${token}` } : {};
    },
    async fetchProfile() {
      if (!msalInstance.getActiveAccount()) {
        return { ok: false, status: 401, user: null, detail: "Nicht angemeldet" };
      }
      const token = await acquireAccessToken({ interactive: false });
      return checkMe(token ? { Authorization: `Bearer ${token}` } : {});
    },
  };
}

async function checkMe(headers) {
  const res = await fetch("/me", { headers });
  const body = await res.json().catch(() => ({}));
  if (res.ok) {
    return { ok: true, status: 200, user: body, detail: "" };
  }
  return {
    ok: false,
    status: res.status,
    user: null,
    detail: body.detail || `HTTP ${res.status}`,
  };
}