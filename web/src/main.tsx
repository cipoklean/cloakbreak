import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import "./index.css";
import App from "./App";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

const systemScriptUrl = "/assets/system.js";
const layoutScriptUrl = "/assets/layout/layout.js";
void import(/* @vite-ignore */ systemScriptUrl).then(() => import(/* @vite-ignore */ layoutScriptUrl));
