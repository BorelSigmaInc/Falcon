package main

import (
	"fmt"
	"net/http"
	"os"
)

func main() {
	addr := env("AGENT_HTTP_ADDR", ":50051")
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"service":"falcon-agent","status":"ok","mode":"stub"}`))
	})
	fmt.Printf("falcon-agent stub listening on %s\n", addr)
	if err := http.ListenAndServe(addr, mux); err != nil {
		panic(err)
	}
}

func env(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}
