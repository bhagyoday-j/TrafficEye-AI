"use client";

import {
  type SessionUser,
  authApi,
  clearTokens,
  getStoredUser,
  getToken,
  setStoredUser,
  setToken,
} from "@/lib/api";
import { createContext, useCallback, useContext, useEffect, useState } from "react";

interface AuthContextValue {
  user: SessionUser | null;
  loading: boolean;
  login: (email: string, password: string) => Promise<void>;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  // The stored session is read synchronously so the first paint is not blank, but
  // it may hold an expired token - only the server can say whether it still works.
  const [user, setUser] = useState<SessionUser | null>(() => getStoredUser());
  const [loading, setLoading] = useState(() => Boolean(getToken()));

  useEffect(() => {
    // No token means signed out - resolve immediately rather than leaving the
    // dashboard on a spinner that never clears.
    if (!getToken()) {
      setLoading(false);
      return;
    }

    let active = true;
    authApi
      .me()
      .then((session) => {
        if (!active) return;
        setUser(session);
        setStoredUser(session);
      })
      .catch(() => {
        // An expired or tampered token must not leave a half-signed-in shell that
        // renders a dashboard whose every request 401s.
        if (!active) return;
        clearTokens();
        setUser(null);
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  const login = useCallback(async (email: string, password: string) => {
    const response = await authApi.login({ email, password });
    // Persist before anything else: every subsequent request reads the token back
    // out of storage, so forgetting this silently signs the user out of the API.
    setToken(response.access_token);
    setStoredUser(response.user);
    setUser(response.user);
    setLoading(false);
  }, []);

  const logout = useCallback(() => {
    clearTokens();
    setUser(null);
    setLoading(false);
  }, []);

  return <AuthContext.Provider value={{ user, loading, login, logout }}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used within an AuthProvider");
  }
  return ctx;
}
