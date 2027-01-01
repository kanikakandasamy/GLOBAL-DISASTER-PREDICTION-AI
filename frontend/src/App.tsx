import { BrowserRouter, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Navbar } from "./components/Navbar";
import { AlertsHistoryPage } from "./pages/AlertsHistoryPage";
import { CyclonesPage } from "./pages/CyclonesPage";
import { GlobalMapPage } from "./pages/GlobalMapPage";
import { ModelsDataPage } from "./pages/ModelsDataPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PredictorLabPage } from "./pages/PredictorLabPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 60_000,
      refetchOnWindowFocus: false,
    },
  },
});

function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <div className="flex min-h-screen flex-col overflow-x-hidden bg-slate-50">
          <Navbar />
          <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
            <Routes>
              <Route path="/" element={<OverviewPage />} />
              <Route path="/map" element={<GlobalMapPage />} />
              <Route path="/predict" element={<PredictorLabPage />} />
              <Route path="/cyclones" element={<CyclonesPage />} />
              <Route path="/alerts" element={<AlertsHistoryPage />} />
              <Route path="/models" element={<ModelsDataPage />} />
              <Route path="*" element={<OverviewPage />} />
            </Routes>
          </main>
          <footer className="border-t border-slate-200 bg-white py-4 text-center text-[11px] text-slate-500">
            Global Disaster Prediction and Early Warning System • Open-Meteo / CEMS GloFAS (CC BY 4.0) • NOAA GHCN-Daily (CC0-1.0) • GDACS & NASA EONET v3
          </footer>
        </div>
      </BrowserRouter>
    </QueryClientProvider>
  );
}

export default App;
