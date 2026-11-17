// Command generate projects the pinned upstream ASR catalog into embedded data.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"imgsearch/internal/transcribe/catalog"
)

func main() {
	source := flag.String("source", "", "pinned upstream catalog directory")
	output := flag.String("output", "", "output JSON file")
	flag.Parse()
	if err := generate(*source, *output); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func generate(source, output string) error {
	files, err := filepath.Glob(filepath.Join(source, "*.json"))
	if err != nil {
		return err
	}
	var models []catalog.Model
	seen := map[string]bool{}
	for _, file := range files {
		if strings.HasPrefix(filepath.Base(file), "_") {
			continue
		}
		data, err := os.ReadFile(file)
		if err != nil {
			return err
		}
		var record struct {
			Variant          string   `json:"variant"`
			Family           string   `json:"family"`
			Languages        []string `json:"languages"`
			LongFormStrategy string   `json:"long_form_strategy"`
			Name             string   `json:"display_name"`
			Repo             string   `json:"published_repo"`
			Capabilities     struct {
				Transcribe struct {
					Supported bool `json:"supported"`
				} `json:"transcribe"`
			} `json:"capabilities"`
			Downloads []struct {
				Quant    string `json:"quant"`
				Filename string `json:"filename"`
				Size     int64  `json:"size_bytes"`
			} `json:"downloads"`
		}
		if err := json.Unmarshal(data, &record); err != nil {
			return fmt.Errorf("%s: %w", file, err)
		}
		if !record.Capabilities.Transcribe.Supported {
			continue
		}
		if record.Variant == "" || record.Name == "" || record.Repo == "" || seen[record.Variant] {
			return fmt.Errorf("%s: missing or duplicate model metadata", file)
		}
		seen[record.Variant] = true
		matches := 0
		for _, d := range record.Downloads {
			if d.Quant == "Q8_0" {
				if d.Filename == "" || d.Size <= 0 {
					return fmt.Errorf("%s: invalid Q8_0 download", file)
				}
				matches++
				models = append(models, catalog.Model{ID: record.Variant, Name: record.Name, Family: record.Family, Languages: record.Languages, LongFormStrategy: record.LongFormStrategy, SizeBytes: d.Size, FileName: d.Filename, URL: "https://huggingface.co/" + record.Repo + "/resolve/main/" + d.Filename})
			}
		}
		if matches != 1 {
			return fmt.Errorf("%s: expected one Q8_0 download, got %d", file, matches)
		}
	}
	if len(models) == 0 {
		return fmt.Errorf("no transcription records in %s", source)
	}
	data, err := json.MarshalIndent(models, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(output, append(data, '\n'), 0644)
}
